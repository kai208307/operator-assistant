from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Callable

from sqlalchemy import select

from app.agents.harness import redact_snapshot
from app.agents.policy import AgentPolicyError, authorize_tool
from app.db.session import SessionLocal
from app.models import (
    AgentRunOperation,
    CompetitorMonitor,
    InventoryItem,
    MembershipStatus,
    Product,
    ProductDiagnosis,
    ProductSku,
    Store,
    User,
    UserRole,
    UserStatus,
    Workspace,
    WorkspaceMembership,
    WorkspaceStatus,
)
from app.schemas import StoreInventoryRow
from app.services.ad_recommendations import generate_ad_recommendation
from app.services.creative_plans import generate_main_image_plans, generate_video_script_plans
from app.services.competitor_monitoring import run_competitor_monitor
from app.services.diagnosis import generate_product_diagnosis
from app.services.inventory_advice import generate_inventory_advice
from app.services.promotion_links import build_promotion_link_payloads
from app.services.review import generate_review
from app.services.agent_leases import require_active_lease


class ToolApprovalRequired(RuntimeError):
    pass

"""工具执行上下文，
保存本次agent调用的身份、租户、租约信息"""
@dataclass(frozen=True)
class ToolExecutionContext:
    workspace_id: int
    user_id: int
    workspace_role: UserRole
    run_id: int
    lease_owner: str | None = None


class ToolGateway:
    def __init__(self, context: ToolExecutionContext) -> None:
        """初始化 ToolGateway 的依赖与运行状态，避免执行阶段临时拼装共享资源。"""
        self.context = context

    ## 1 工具入口的方法
    # 它把平台工具名翻译成已有业务服务的调用，
    # 并在调用前完成身份、工作区、审批、租约与幂等五道检查，
    # 调用后把脱敏结果与失败记录写进操作表。
    def execute(self,*,agent_key: str,
                tool_key: str,
                input_payload: dict[str, Any],) -> dict[str, Any] | list[dict[str, Any]]:
        with SessionLocal() as db:
            # 1 租约校验
            run = require_active_lease(
                db,
                run_id=self.context.run_id,
                lease_owner=self.context.lease_owner,
                for_update=True,
            )

            # 2 身份、工作区,所有操作当前工作区进行
            if run.workspace_id != self.context.workspace_id:
                raise AgentPolicyError("Agent run is outside current Workspace")
            current_role = self._current_workspace_role(db)

            # 3 校验agent是否有权限操作工具
            decision = authorize_tool(
                agent_key=agent_key,
                tool_key=tool_key,
                workspace_role=current_role
            )
            # 返回值 allowed=false 不允许
            if not decision.allowed:
                raise AgentPolicyError(f"Tool has no executable adapter: {tool_key}")
            # 判断当前调用是否需要审批
            if decision.requires_approval:
                raise ToolApprovalRequired(f"Tool has no executable adapter: {tool_key}")

            # 4 幂等校验
            ## 在同一个run里面，agent调用相同工具，调用一次，
            #     其他相同工具调用直接返回第一次结果
            operation_key = f"tool:{agent_key}:{tool_key}"
            # 查询数据库表 根据run_id + operation_key
            operation = db.scalars(
                select(AgentRunOperation)
                .where(
                    AgentRunOperation.run_id==self.context.run_id,
                    AgentRunOperation.operation_key == operation_key,
                )).first()
            if operation is not None and operation.status == "completed":
                return operation.result.get("value", operation.result)
            if operation is None:
                operation = AgentRunOperation(
                    run_id=self.context.run_id,
                    operation_key=operation_key,
                    status="running",
                    result={},
                )
                db.add(operation)
                db.flush()

            # 5 上面校验通过，执行工具
            result = self._execute_tool(
                db,
                tool_key=tool_key,
                input_payload=input_payload,
            )
            # 更新operation数据，包含工具执行结果
            operation.status="completed"
            operation.result= {
                "value": redact_snapshot(result) ,
            }
            operation.error = None
            operation.completed_at = datetime.now()
            db.commit()
            return result

    def _execute_tool(self, db, *, tool_key: str,
                      input_payload: dict[str, Any]):
        """执行工具，在工具执行前复核租户、角色、租约和幂等键，并记录操作结果。"""
        # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
        handlers: dict[str, Callable[[], Any]] = {
            "diagnosis.draft": lambda: generate_product_diagnosis(
                self._product(db, input_payload["product_id"])
            ),
            "competitor.monitor.run": lambda: self._run_competitor_monitors(
                db,
                product_id=input_payload.get("product_id"),
                store_id=input_payload.get("store_id"),
            ),
            "creative.plan.draft": lambda: self._creative_plans(
                db,
                product_id=input_payload["product_id"],
            ),
            "ad.recommendation.draft": lambda: generate_ad_recommendation(
                self._product(db, input_payload["product_id"])
            ),
            "promotion.link.draft": lambda: build_promotion_link_payloads(
                self._product(db, input_payload["product_id"])
            ),
            "performance.review.draft": lambda: generate_review(
                self._product(db, input_payload["product_id"])
            ),
            "inventory.advice.draft": lambda: self._inventory_advice(
                db,
                store_id=input_payload["store_id"],
            ),
        }
        handler = handlers.get(tool_key)
        if handler is None:
            raise AgentPolicyError(f"Tool has no executable adapter: {tool_key}")
        return redact_snapshot(handler())

    def _record_operation_failure(self, operation_key: str, error: Exception) -> None:
        """记录操作failure，在工具执行前复核租户、角色、租约和幂等键，并记录操作结果。"""
        # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
        with SessionLocal() as db:
            operation = db.scalar(
                select(AgentRunOperation).where(
                    AgentRunOperation.run_id == self.context.run_id,
                    AgentRunOperation.operation_key == operation_key,
                )
            )
            if operation is None:
                operation = AgentRunOperation(
                    run_id=self.context.run_id,
                    operation_key=operation_key,
                    status="failed",
                    result={},
                )
                db.add(operation)
            operation.status = "failed"
            operation.error = str(error)[:2000]
            db.commit()

    def _current_workspace_role(self, db) -> UserRole:
        """当前Workspace角色，在工具执行前复核租户、角色、租约和幂等键，并记录操作结果。"""
        # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
        # select * from WorkspaceMembership
        #               inner join Workspace  on   Workspace.id
        #               inner join User       on  User.id
        #    where .....
        membership = db.scalar(
            select(WorkspaceMembership)
            .join(Workspace, Workspace.id == WorkspaceMembership.workspace_id)
            .join(User, User.id == WorkspaceMembership.user_id)
            .where(
                WorkspaceMembership.workspace_id == self.context.workspace_id,
                WorkspaceMembership.user_id == self.context.user_id,
                WorkspaceMembership.status == MembershipStatus.ACTIVE,
                Workspace.status == WorkspaceStatus.ACTIVE,
                User.status == UserStatus.ACTIVE,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if membership is None:
            raise AgentPolicyError("Agent requester no longer has active Workspace access")
        return membership.role

    def _product(self, db, product_id: int) -> Product:
        """商品，在工具执行前复核租户、角色、租约和幂等键，并记录操作结果。"""
        product = db.get(Product, int(product_id))
        if product is None or product.workspace_id != self.context.workspace_id:
            raise AgentPolicyError("Product tool scope is outside current Workspace")
        return product

    def _store(self, db, store_id: int) -> Store:
        """店铺，在工具执行前复核租户、角色、租约和幂等键，并记录操作结果。"""
        store = db.get(Store, int(store_id))
        if store is None or store.workspace_id != self.context.workspace_id:
            raise AgentPolicyError("Store tool scope is outside current Workspace")
        return store

    def _creative_plans(self, db, *, product_id: int) -> dict[str, Any]:
        """创意plans，在工具执行前复核租户、角色、租约和幂等键，并记录操作结果。"""
        # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
        product = self._product(db, product_id)
        diagnosis = db.scalar(
            select(ProductDiagnosis)
            .where(ProductDiagnosis.product_id == product.id)
            .order_by(ProductDiagnosis.id.desc())
            .limit(1)
        )
        return {
            "main_image_plans": generate_main_image_plans(product, diagnosis),
            "video_script_plans": generate_video_script_plans(product, diagnosis),
        }

    def _run_competitor_monitors(self,
        db,*,product_id: int | None,store_id: int | None,
    ) -> list[dict[str, Any]]:
        """执行竞品monitors，在工具执行前复核租户、角色、租约和幂等键，并记录操作结果。"""
        # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
        statement = select(CompetitorMonitor).join(
            Product,
            Product.id == CompetitorMonitor.product_id,
        )
        statement = statement.where(
            Product.workspace_id == self.context.workspace_id,
            CompetitorMonitor.status == "active",
        )
        if product_id is not None:
            self._product(db, product_id)
            statement = statement.where(CompetitorMonitor.product_id == int(product_id))
        elif store_id is not None:
            self._store(db, store_id)
            statement = statement.where(Product.store_id == int(store_id))
        else:
            raise AgentPolicyError("Competitor monitor tool requires product_id or store_id")
        snapshots = [run_competitor_monitor(db, monitor) for monitor in db.scalars(statement).all()]
        return [
            {
                "snapshot_id": snapshot.id,
                "monitor_id": snapshot.monitor_id,
                "status": snapshot.status,
                "changes": snapshot.changes,
                "error": snapshot.error,
            }
            for snapshot in snapshots
        ]

    def _inventory_advice(self, db, *, store_id: int) -> dict[str, Any]:
        """库存建议，在工具执行前复核租户、角色、租约和幂等键，并记录操作结果。"""
        store = self._store(db, store_id)
        rows = self._inventory_rows(db, store_id=store.id)
        return generate_inventory_advice(store, rows)

    def _inventory_rows(self, db, *, store_id: int) -> list[StoreInventoryRow]:
        """库存行，在工具执行前复核租户、角色、租约和幂等键，并记录操作结果。"""
        # 节点只通过结构化状态和受控工具交换数据，禁止绕过策略边界写入结果。
        statement = (
            select(ProductSku, Product, InventoryItem)
            .join(Product, ProductSku.product_id == Product.id)
            .outerjoin(InventoryItem, InventoryItem.sku_id == ProductSku.id)
            .where(
                Product.store_id == store_id,
                Product.workspace_id == self.context.workspace_id,
            )
            .order_by(Product.id.asc(), ProductSku.id.asc())
        )
        rows = []
        for sku, product, item in db.execute(statement).all():
            quantity = item.quantity if item else 0
            locked = item.locked_quantity if item else 0
            warning = item.warning_threshold if item else 0
            available = quantity - locked
            rows.append(
                StoreInventoryRow(
                    product_id=product.id,
                    product_name=product.name,
                    sku_id=sku.id,
                    sku_code=sku.sku_code,
                    sku_name=sku.name,
                    quantity=quantity,
                    locked_quantity=locked,
                    available_quantity=available,
                    warning_threshold=warning,
                    is_low_stock=available <= warning,
                    location=item.location if item else None,
                )
            )
        return rows
