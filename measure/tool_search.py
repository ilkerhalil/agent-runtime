"""The same tasks with and without tool search, for 5 to 80 granted tools (GTW-12).

Settings: MEASURE_MODEL_URL (ends in /v1), MEASURE_MODEL_KEY, MEASURE_MODEL_NAME. Without a URL a
scripted model runs: it shows that the loop works and how many tokens each way sends, and its
success says only whether the search returned the needed tool. It is not a model's success rate.

Tokens are counted with tiktoken o200k_base over the request's tools and messages: a real
tokenizer, not the one of the company model.
"""

import json
import os
import time
from types import SimpleNamespace
from typing import Any

import tiktoken
from docket_runner import ToolRegistry, ToolSpec
from langchain.agents import create_agent
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    convert_to_openai_messages,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI

from agent_box.guard import GuardedTool
from agent_box.tool_search import offered_tools

SIZES = (5, 10, 20, 40, 80)
SYSTEM = "Sen bir yardımcı asistansın. İsteği yerine getirmek için uygun aracı çağır."
ENCODING = tiktoken.get_encoding("o200k_base")

# (name, description, arguments). The first five are the ones the tasks need; a catalog of
# n tools is the first n lines.
OWN = [
    ("card.get_statement", "Güncel kart ekstresi özetini getirir", ["period"]),
    ("card.create_installment", "Onaylı bir harcamayı taksitlendirir", ["amount", "installments"]),
    ("kb.search", "Kurum bilgi tabanında yürürlükteki kural belgelerini arar", ["query"]),
    ("branch.find", "Verilen ilçedeki şubeleri ve çalışma saatlerini listeler", ["district"]),
    ("fx.get_rate", "Döviz kurunun güncel alış ve satış değerini verir", ["currency"]),
]
AREAS = {
    "account": "Hesap", "loan": "Kredi", "insurance": "Sigorta", "invoice": "Fatura",
    "payroll": "Maaş ödemesi", "pos": "Üye işyeri cihazı", "fund": "Yatırım fonu",
    "pension": "Emeklilik planı", "safe": "Kiralık kasa", "cheque": "Çek",
    "campaign": "Kampanya", "complaint": "Şikayet kaydı", "address": "Adres bilgisi",
    "limit": "Limit talebi", "transfer": "Para transferi",
}  # fmt: skip
ACTIONS = {
    "list": ("kayıtlarını listeler", ["customer_id", "from_date"]),
    "get": ("kaydının ayrıntısını getirir", ["record_id"]),
    "create": ("için yeni bir talep açar", ["customer_id", "note"]),
    "update": ("kaydındaki bilgileri günceller", ["record_id", "note"]),
    "cancel": ("talebini iptal eder", ["record_id", "reason"]),
}
CATALOG = OWN + [
    (f"{area}.{action}", f"{title} {text}", arguments)
    for action, (text, arguments) in ACTIONS.items()
    for area, title in AREAS.items()
]
TASKS = [
    ("Ekstremi özetler misin?", "card.get_statement", {"period": "2026-12"}),
    ("Bu ayki kart borcum ne kadar?", "card.get_statement", {"period": "2026-12"}),
    ("1200 TL harcamamı 6 taksite böl.", "card.create_installment",
     {"amount": "1200", "installments": "6"}),
    ("Taksitlendirme yapmak istiyorum: 900 TL, 3 ay.", "card.create_installment",
     {"amount": "900", "installments": "3"}),
    ("Gecikme faizi kuralını bilgi tabanında ara.", "kb.search", {"query": "gecikme faizi"}),
    ("İade süresiyle ilgili belge var mı?", "kb.search", {"query": "iade süresi"}),
    ("Kadıköy'deki şubeler kaçta kapanıyor?", "branch.find", {"district": "Kadıköy"}),
    ("IŞIKLAR tarafında şube arıyorum.", "branch.find", {"district": "Işıklar"}),
    ("Dolar kuru kaç?", "fx.get_rate", {"currency": "USD"}),
    ("Euro almak istiyorum, kurları söyle.", "fx.get_rate", {"currency": "EUR"}),
]  # fmt: skip


class Bench:
    """What `offered_tools` needs of the guard, without a gateway: records the calls."""

    def __init__(self, size: int) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        specs = [
            ToolSpec(
                name=name,
                handler=lambda args: args,
                description=description,
                parameters={
                    "type": "object",
                    "additionalProperties": False,
                    "required": arguments,
                    "properties": {a: {"type": "string"} for a in arguments},
                },
            )
            for name, description, arguments in CATALOG[:size]
        ]
        self.ctx = SimpleNamespace(tools=ToolRegistry(specs))
        self.platform = SimpleNamespace(event=lambda *a, **k: None)

    def tool(self, name: str) -> BaseTool:
        spec = self.ctx.tools.get(name)
        assert spec is not None

        def call(**args: Any) -> str:
            self.calls.append((name, args))
            return '{"status": "ok"}'

        return GuardedTool.from_function(
            func=call, name=name, description=spec.description, args_schema=spec.parameters
        )

    def _start(self, kind: str) -> int:
        return 0

    def _finished(self, step: int, started: float, **data: str) -> None:
        pass


def count(messages: list[BaseMessage], tools: list[dict[str, Any]]) -> tuple[int, int]:
    """Tokens of the tool definitions, and of the whole request."""
    defined = len(ENCODING.encode(json.dumps(tools, ensure_ascii=False)))
    said = json.dumps(convert_to_openai_messages(messages), ensure_ascii=False)
    return defined, defined + len(ENCODING.encode(said))


class Scripted(BaseChatModel):
    """Knows the right tool and arguments, and calls it only if it is shown it."""

    target: str
    arguments: dict[str, Any]

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        names = [t["function"]["name"] for t in kwargs["tools"]]
        results = [m for m in messages if isinstance(m, ToolMessage)]
        call: tuple[str, dict[str, Any]] | None = None
        if results and results[-1].name != "search_tools":
            pass
        elif self.target in names:
            call = self.target, self.arguments
        elif not results:
            asked = next(m for m in messages if isinstance(m, HumanMessage))
            call = "search_tools", {"query": asked.text}
        elif any(t["name"] == self.target for t in json.loads(results[-1].text)["tools"]):
            call = "call_tool", {"name": self.target, "arguments": self.arguments}
        calls = [{"name": call[0], "args": call[1], "id": f"c{len(results)}"}] if call else []
        message = AIMessage("" if call else "bitti", tool_calls=calls)
        return ChatResult(generations=[ChatGeneration(message=message)])


class Counted(ChatOpenAI):
    """A real model, with the tokens of each request counted the same way."""

    seen: list[tuple[int, int]] = []

    def _generate(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> ChatResult:
        self.seen.append(count(messages, kwargs.get("tools") or []))
        return super()._generate(messages, *args, **kwargs)


class Counting(Scripted):
    seen: list[tuple[int, int]] = []

    def _generate(
        self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        self.seen.append(count(messages, kwargs["tools"]))
        return super()._generate(messages, stop, run_manager, **kwargs)


def measure(size: int, over: int | None) -> dict[str, float]:
    url = os.environ.get("MEASURE_MODEL_URL")
    right, defined, total, calls = 0, 0, 0, 0
    started = time.monotonic()
    for text, target, arguments in TASKS:
        bench = Bench(size)
        names = tuple(name for name, _, _ in CATALOG[:size])
        model: Counted | Counting
        if url:
            model = Counted(
                base_url=url,
                api_key=os.environ["MEASURE_MODEL_KEY"],
                model=os.environ["MEASURE_MODEL_NAME"],
                temperature=0,
            )
        else:
            model = Counting(target=target, arguments=arguments)
        model.seen = []
        tools = offered_tools(bench, names, over)  # type: ignore[arg-type]
        graph = create_agent(model, tools, system_prompt=SYSTEM)
        try:
            graph.invoke({"messages": [HumanMessage(text)]}, {"recursion_limit": 12})
        except Exception as exc:  # noqa: BLE001 - a failed task is a result
            print(f"  {size} tools, {text!r}: {type(exc).__name__}")
        # A real model words its arguments its own way: there the tool alone is judged.
        right += any(
            name == target and (bool(url) or args == arguments) for name, args in bench.calls
        )
        calls += len(model.seen)
        defined += sum(d for d, _ in model.seen)
        total += sum(t for _, t in model.seen)
    return {
        "right": right,
        "calls": calls / len(TASKS),
        "defined": defined / max(calls, 1),
        "total": total / len(TASKS),
        "ms": (time.monotonic() - started) * 1000 / len(TASKS),
    }


def main() -> None:
    real = os.environ.get("MEASURE_MODEL_NAME") if os.environ.get("MEASURE_MODEL_URL") else None
    print(f"model: {real or 'scripted (not a success rate)'}; {len(TASKS)} tasks; o200k_base")
    print("tools | way    | right | model calls | tool def tokens/call | tokens/task | ms/task")
    for size in SIZES:
        for way, over in (("direct", None), ("search", 0)):
            r = measure(size, over)
            print(
                f"{size:5} | {way:6} | {r['right']:2.0f}/{len(TASKS)} | {r['calls']:11.1f} | "
                f"{r['defined']:20.0f} | {r['total']:11.0f} | {r['ms']:7.1f}"
            )


if __name__ == "__main__":
    main()
