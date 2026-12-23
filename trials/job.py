"""The one small job both engines run: look up an order with a tool and answer."""

from typing import Any

ORDER_TOOL = "get_order_status"
ORDER_DESCRIPTION = "Returns the status of one order."
ORDER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"order_id": {"type": "string"}},
    "required": ["order_id"],
}
PROMPT_MARKER = "PROMPT-MARKER-7731"
PROMPT = f'{PROMPT_MARKER} S-1001? CALL {ORDER_TOOL} {{"order_id": "S-1001"}}'
RESULT = "S-1001: shipped"
MISSING = f"CALL {ORDER_TOOL} {{}}"
BROKEN = f"CALL {ORDER_TOOL} {{oops}}"
LOOP = f'LOOP {ORDER_TOOL} {{"order_id": "S-1001"}}'
