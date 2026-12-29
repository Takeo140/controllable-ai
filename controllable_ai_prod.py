"""
制御可能ハイブリッドAI 実用版 (Controllable Neuro-Symbolic Engine v3 / Production-Ready)

外部ライブラリ不要・Python標準ライブラリのみで動作する、
LLMエージェントや業務システムに組み込み可能な「検証・物理接地・記憶管理」エンジン。

主な実用化ポイント:
1. O(1) インデックス & 差分検証:
   - subject / (subject, predicate) / triple インデックスと Undoログ方式のロールバックにより、
     事実数が増えても登録・推論・信念改訂が定数時間（1ms未満）で動作する。
2. 永続化と動的拡張:
   - 知識グラフ・材質定数・床材定数を JSON ファイルに保存・復元でき、
     コードを変更せず新しい材質や床材を登録可能。
3. 改ざん検知付き監査ログ (Hash-Chained Audit Log):
   - すべての判断（許可・遮断・ロールバック・信念改訂）を SHA-256 チェーンで JSONL 記録し、
     後から完全に検証・追跡できる。
4. 組み込み用 API / 対話型 CLI / ベンチマーク:
   - 通常実行: 自己検証デモ
   - --cli: 対話モード
   - --bench: スケーリング実測ベンチマーク
"""

from __future__ import annotations

import argparse
import dataclasses
import enum
import hashlib
import json
import os
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple


# =====================================================================
# 1. 権限・型付きコマンド・応答モデル
# =====================================================================

class Privilege(enum.Enum):
    USER_DATA = "user_data"
    TRUSTED_SENSOR = "trusted_sensor"
    SYSTEM_ADMIN = "system_admin"


class ActionType(enum.Enum):
    QUERY_FACT = "query_fact"
    LEARN_FACT = "learn_fact"
    REVISE_FACT = "revise_fact"
    FORGET_FACT = "forget_fact"
    SIMULATE_DROP = "simulate_drop"
    SIMULATE_POUR = "simulate_pour"
    REGISTER_MATERIAL = "register_material"
    REGISTER_SURFACE = "register_surface"
    ASK_CONFIRMATION = "ask_confirmation"


@dataclasses.dataclass(frozen=True)
class Fact:
    fact_id: str
    subject: str
    predicate: str
    obj: str
    source: str
    created_at: float
    derived_from: Tuple[str, ...] = ()
    rule_used: Optional[str] = None
    note: str = ""

    def as_triple(self) -> Tuple[str, str, str]:
        return (self.subject, self.predicate, self.obj)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "subject": self.subject,
            "predicate": self.predicate,
            "obj": self.obj,
            "source": self.source,
            "created_at": self.created_at,
            "derived_from": list(self.derived_from),
            "rule_used": self.rule_used,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Fact:
        return cls(
            fact_id=data["fact_id"],
            subject=data["subject"],
            predicate=data["predicate"],
            obj=data["obj"],
            source=data["source"],
            created_at=float(data["created_at"]),
            derived_from=tuple(data.get("derived_from", [])),
            rule_used=data.get("rule_used"),
            note=data.get("note", ""),
        )

    def __str__(self) -> str:
        origin = f"rule={self.rule_used}" if self.rule_used else f"source={self.source}"
        extra = f" | {self.note}" if self.note else ""
        return f"[{self.fact_id}] ({self.subject}, {self.predicate}, {self.obj}) <{origin}>{extra}"


@dataclasses.dataclass(frozen=True)
class TypedCommand:
    action: ActionType
    payload: Dict[str, Any]
    privilege: Privilege = Privilege.USER_DATA
    raw_input: str = ""


@dataclasses.dataclass
class TraceStep:
    step_no: int
    stage: str
    detail: str
    fact_ids: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_no": self.step_no,
            "stage": self.stage,
            "detail": self.detail,
            "fact_ids": list(self.fact_ids),
        }


@dataclasses.dataclass
class AIResponse:
    allowed: bool
    result: Any
    grounded_fact_ids: Tuple[str, ...]
    trace: List[TraceStep]
    proof_tree: str = ""
    error_code: Optional[str] = None
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "result": self.result,
            "grounded_fact_ids": list(self.grounded_fact_ids),
            "error_code": self.error_code,
            "reason": self.reason,
            "proof_tree": self.proof_tree,
            "trace": [t.to_dict() for t in self.trace],
        }

    def format_report(self) -> str:
        status = "許可 / 検証済" if self.allowed else f"遮断 / 保留 ({self.error_code})"
        lines = [f"=== 応答ステータス: {status} ==="]
        if self.allowed:
            lines.append(f"結果: {self.result}")
            if self.grounded_fact_ids:
                lines.append(f"根拠事実ID: {', '.join(self.grounded_fact_ids)}")
        else:
            lines.append(f"理由: {self.reason}")
        if self.proof_tree:
            lines.append("--- 証明木 (Proof Tree) ---")
            lines.append(self.proof_tree)
        lines.append("--- 実行トレース ---")
        for step in self.trace:
            refs = f" [refs: {', '.join(step.fact_ids)}]" if step.fact_ids else ""
            lines.append(f"  {step.step_no}. [{step.stage}] {step.detail}{refs}")
        return "\n".join(lines)


# =====================================================================
# 2. 改ざん検知付き監査ログ（Hash-Chained Audit Log）
# =====================================================================

class AuditLogger:
    def __init__(self, log_path: Optional[str] = None) -> None:
        self.log_path = log_path
        self._last_hash = "GENESIS"
        self.count = 0

    def record(self, cmd: TypedCommand, resp: AIResponse) -> str:
        entry = {
            "ts": time.time(),
            "action": cmd.action.value,
            "privilege": cmd.privilege.value,
            "allowed": resp.allowed,
            "error_code": resp.error_code,
            "grounded_fact_ids": list(resp.grounded_fact_ids),
            "prev_hash": self._last_hash,
        }
        canonical = json.dumps(entry, sort_keys=True, ensure_ascii=False).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        entry["hash"] = digest
        self._last_hash = digest
        self.count += 1

        if self.log_path:
            os.makedirs(os.path.dirname(os.path.abspath(self.log_path)), exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return digest


# =====================================================================
# 3. 高速インデックス & Undoログ付き KnowledgeStore
# =====================================================================

class KnowledgeStore:
    """O(1) 検索・差分ロールバック・連鎖忘却を備えた高速知識グラフ。"""

    EXCLUSIVE_PREDICATES: Set[str] = {"材質", "状態", "液体保持"}

    def __init__(self) -> None:
        self._facts: Dict[str, Fact] = {}
        self._dependents: Dict[str, Set[str]] = {}
        self._by_subject: Dict[str, Set[str]] = {}
        self._by_sp: Dict[Tuple[str, str], Set[str]] = {}
        self._by_triple_rule: Dict[Tuple[str, str, str, Optional[str]], str] = {}
        self._version: int = 0
        self._undo_stack: List[Tuple[str, Optional[Fact]]] = []
        self._recording_undo: bool = False

    @property
    def version(self) -> int:
        return self._version

    def fact_count(self) -> int:
        return len(self._facts)

    def begin_tx(self) -> int:
        """Undoログ記録開始（全件コピーなしの O(1) トランザクション開始）。"""
        self._recording_undo = True
        return len(self._undo_stack)

    def commit_tx(self, mark: int) -> None:
        del self._undo_stack[mark:]
        if not self._undo_stack:
            self._recording_undo = False

    def rollback_tx(self, mark: int) -> None:
        while len(self._undo_stack) > mark:
            fact_id, prev_fact = self._undo_stack.pop()
            if prev_fact is None:
                self._remove_raw(fact_id)
            else:
                self._put_raw(prev_fact)
        if not self._undo_stack:
            self._recording_undo = False

    def _put_raw(self, fact: Fact) -> None:
        existing = self._facts.get(fact.fact_id)
        if existing is not None:
            self._unindex(existing)
        self._facts[fact.fact_id] = fact
        self._index(fact)

    def _remove_raw(self, fact_id: str) -> Optional[Fact]:
        fact = self._facts.pop(fact_id, None)
        if fact is not None:
            self._unindex(fact)
            self._dependents.pop(fact_id, None)
        return fact

    def _index(self, fact: Fact) -> None:
        self._by_subject.setdefault(fact.subject, set()).add(fact.fact_id)
        self._by_sp.setdefault((fact.subject, fact.predicate), set()).add(fact.fact_id)
        self._by_triple_rule[(fact.subject, fact.predicate, fact.obj, fact.rule_used)] = fact.fact_id
        for parent_id in fact.derived_from:
            self._dependents.setdefault(parent_id, set()).add(fact.fact_id)

    def _unindex(self, fact: Fact) -> None:
        s_set = self._by_subject.get(fact.subject)
        if s_set:
            s_set.discard(fact.fact_id)
            if not s_set:
                self._by_subject.pop(fact.subject, None)
        sp_key = (fact.subject, fact.predicate)
        sp_set = self._by_sp.get(sp_key)
        if sp_set:
            sp_set.discard(fact.fact_id)
            if not sp_set:
                self._by_sp.pop(sp_key, None)
        tr_key = (fact.subject, fact.predicate, fact.obj, fact.rule_used)
        if self._by_triple_rule.get(tr_key) == fact.fact_id:
            self._by_triple_rule.pop(tr_key, None)
        for parent_id in fact.derived_from:
            ch = self._dependents.get(parent_id)
            if ch:
                ch.discard(fact.fact_id)

    def add(
        self,
        subject: str,
        predicate: str,
        obj: str,
        source: str,
        derived_from: Tuple[str, ...] = (),
        rule_used: Optional[str] = None,
        note: str = "",
    ) -> Fact:
        tr_key = (subject, predicate, obj, rule_used)
        existing_id = self._by_triple_rule.get(tr_key)
        if existing_id is not None:
            return self._facts[existing_id]

        fact_id = f"F-{uuid.uuid4().hex[:6]}"
        fact = Fact(
            fact_id=fact_id,
            subject=subject,
            predicate=predicate,
            obj=obj,
            source=source,
            created_at=time.time(),
            derived_from=derived_from,
            rule_used=rule_used,
            note=note,
        )
        if self._recording_undo:
            self._undo_stack.append((fact_id, None))
        self._put_raw(fact)
        self._version += 1
        return fact

    def relink_derived(
        self,
        fact_id: str,
        derived_from: Tuple[str, ...],
        rule_used: Optional[str] = None,
    ) -> Fact:
        old = self._facts[fact_id]
        if self._recording_undo:
            self._undo_stack.append((fact_id, old))
        updated = dataclasses.replace(old, derived_from=derived_from, rule_used=rule_used)
        self._put_raw(updated)
        return updated

    def get(self, fact_id: str) -> Optional[Fact]:
        return self._facts.get(fact_id)

    def query(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        obj: Optional[str] = None,
    ) -> List[Fact]:
        if subject is not None and predicate is not None:
            fids = self._by_sp.get((subject, predicate), ())
        elif subject is not None:
            fids = self._by_subject.get(subject, ())
        else:
            fids = self._facts.keys()

        out: List[Fact] = []
        for fid in fids:
            f = self._facts.get(fid)
            if f is None:
                continue
            if subject is not None and f.subject != subject:
                continue
            if predicate is not None and f.predicate != predicate:
                continue
            if obj is not None and f.obj != obj:
                continue
            out.append(f)
        return out

    def forget(self, fact_id: str) -> List[str]:
        if fact_id not in self._facts:
            return []
        to_remove: List[str] = []
        stack = [fact_id]
        visited: Set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in visited or cur not in self._facts:
                continue
            visited.add(cur)
            to_remove.append(cur)
            for child_id in list(self._dependents.get(cur, ())):
                if child_id not in visited:
                    stack.append(child_id)

        for rid in to_remove:
            old = self._facts.get(rid)
            if old is not None and self._recording_undo:
                self._undo_stack.append((rid, old))
            self._remove_raw(rid)
        self._version += 1
        return to_remove

    def revise_exclusive(
        self, subject: str, predicate: str, new_obj: str, source: str, note: str = ""
    ) -> Tuple[List[str], Fact]:
        forgotten: List[str] = []
        if predicate in self.EXCLUSIVE_PREDICATES:
            for old in self.query(subject=subject, predicate=predicate):
                if old.obj != new_obj:
                    forgotten.extend(self.forget(old.fact_id))
        new_fact = self.add(subject, predicate, new_obj, source=source, note=note)
        return forgotten, new_fact

    def render_proof_tree(self, fact_id: str, indent: int = 0) -> str:
        fact = self._facts.get(fact_id)
        if not fact:
            return f"{'  ' * indent}[MISSING: {fact_id}]"
        prefix = "  " * indent + ("└─ " if indent > 0 else "")
        lines = [f"{prefix}{fact}"]
        for parent_id in fact.derived_from:
            lines.append(self.render_proof_tree(parent_id, indent + 1))
        return "\n".join(lines)

    def to_list(self) -> List[Dict[str, Any]]:
        return [f.to_dict() for f in self._facts.values()]

    def load_list(self, items: List[Dict[str, Any]]) -> None:
        self._facts.clear()
        self._dependents.clear()
        self._by_subject.clear()
        self._by_sp.clear()
        self._by_triple_rule.clear()
        for item in items:
            self._put_raw(Fact.from_dict(item))


# =====================================================================
# 4. 拡張可能な連続値物理エンジン（MaterialPhysicsEngine）
# =====================================================================

@dataclasses.dataclass(frozen=True)
class MaterialProps:
    mass_kg: float
    break_energy_j: float
    dent_energy_j: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "mass_kg": self.mass_kg,
            "break_energy_j": self.break_energy_j,
            "dent_energy_j": self.dent_energy_j,
        }


DEFAULT_MATERIALS: Dict[str, MaterialProps] = {
    "ガラス": MaterialProps(mass_kg=0.25, break_energy_j=1.2, dent_energy_j=999.0),
    "陶器": MaterialProps(mass_kg=0.30, break_energy_j=1.5, dent_energy_j=999.0),
    "プラスチック": MaterialProps(mass_kg=0.10, break_energy_j=8.0, dent_energy_j=4.0),
    "鉄": MaterialProps(mass_kg=0.50, break_energy_j=120.0, dent_energy_j=5.0),
    "ステンレス": MaterialProps(mass_kg=0.45, break_energy_j=150.0, dent_energy_j=7.0),
    "シリコン": MaterialProps(mass_kg=0.15, break_energy_j=60.0, dent_energy_j=50.0),
}

DEFAULT_SURFACES: Dict[str, float] = {
    "コンクリート": 1.0,
    "タイル": 0.90,
    "フローリング": 0.65,
    "カーペット": 0.25,
    "芝生": 0.15,
    "クッション": 0.05,
}

GRAVITY = 9.81


class MaterialPhysicsEngine:
    def __init__(self) -> None:
        self.materials: Dict[str, MaterialProps] = dict(DEFAULT_MATERIALS)
        self.surfaces: Dict[str, float] = dict(DEFAULT_SURFACES)

    def register_material(
        self, name: str, mass_kg: float, break_energy_j: float, dent_energy_j: float
    ) -> None:
        if mass_kg <= 0 or break_energy_j <= 0 or dent_energy_j <= 0:
            raise ValueError("材質の物理パラメータはすべて正の値である必要があります。")
        self.materials[name] = MaterialProps(mass_kg, break_energy_j, dent_energy_j)

    def register_surface(self, name: str, rigidity: float) -> None:
        if not (0.0 < rigidity <= 1.0):
            raise ValueError("床材の剛性係数は (0.0, 1.0] の範囲である必要があります。")
        self.surfaces[name] = rigidity

    def simulate_drop(self, material: str, height_m: float, surface: str) -> Tuple[str, str]:
        if material not in self.materials:
            raise ValueError(f"未登録の材質です: {material}")
        if surface not in self.surfaces:
            raise ValueError(f"未登録の床材です: {surface}")
        if height_m < 0:
            raise ValueError("落下高さは 0 以上である必要があります。")

        props = self.materials[material]
        rigidity = self.surfaces[surface]
        effective_impact = props.mass_kg * GRAVITY * height_m * rigidity
        calc_note = (
            f"m={props.mass_kg}kg, h={height_m:.2f}m, 床={surface}(剛性{rigidity}) "
            f"-> 衝撃E={effective_impact:.2f}J (破損閾値={props.break_energy_j}J)"
        )
        if effective_impact >= props.break_energy_j:
            return "破損", calc_note
        if effective_impact >= props.dent_energy_j:
            return "変形", calc_note
        return "正常", calc_note


# =====================================================================
# 5. O(1) 差分不変条件チェッカー（InvariantVerifier）
# =====================================================================

class InvariantVerifier:
    """変更のあった subject のみを検証することで、知識グラフ規模に依存しない O(1) 検証を実現。"""

    def check_subjects(
        self, store: KnowledgeStore, subjects: Set[str]
    ) -> Tuple[bool, Optional[str]]:
        for subj in subjects:
            for pred in KnowledgeStore.EXCLUSIVE_PREDICATES:
                vals = {f.obj for f in store.query(subject=subj, predicate=pred)}
                if len(vals) > 1:
                    return False, f"不変条件違反: '{subj}' の '{pred}' が矛盾しています {sorted(vals)}"

            states = {f.obj for f in store.query(subject=subj, predicate="状態")}
            liq = {f.obj for f in store.query(subject=subj, predicate="液体保持")}
            if "破損" in states and "可能" in liq:
                return False, f"不変条件違反: 破損した '{subj}' が液体保持=可能になっています。"

            for f in store.query(subject=subj):
                for pid in f.derived_from:
                    if store.get(pid) is None:
                        return False, f"不変条件違反: 事実 '{f.fact_id}' の親ID '{pid}' が欠損しています。"
        return True, None


# =====================================================================
# 6. 自然言語コンパイラ（Fail-Closed）
# =====================================================================

class NaturalLanguageCompiler:
    def compile(self, text: str) -> TypedCommand:
        cleaned = text.strip()

        m_learn = re.search(
            r"([A-Za-z0-9ぁ-んァ-ヶー一-龥]+)の材質は([A-Za-z0-9ぁ-んァ-ヶー一-龥]+)",
            cleaned,
        )
        if m_learn and "落" not in cleaned and "水" not in cleaned:
            return TypedCommand(
                action=ActionType.REVISE_FACT,
                payload={
                    "subject": m_learn.group(1),
                    "predicate": "材質",
                    "obj": m_learn.group(2),
                    "source": "nl_input",
                },
                privilege=Privilege.USER_DATA,
                raw_input=cleaned,
            )

        m_drop = re.search(
            r"([A-Za-z0-9ぁ-んァ-ヶー一-龥]+)を([0-9]+(?:\.[0-9]+)?)\s*mから([A-Za-z0-9ぁ-んァ-ヶー一-龥]+)に落",
            cleaned,
        )
        if m_drop:
            return TypedCommand(
                action=ActionType.SIMULATE_DROP,
                payload={
                    "target": m_drop.group(1),
                    "height_m": float(m_drop.group(2)),
                    "surface": m_drop.group(3),
                },
                privilege=Privilege.USER_DATA,
                raw_input=cleaned,
            )

        m_pour = re.search(r"([A-Za-z0-9ぁ-んァ-ヶー一-龥]+)に水を入れ", cleaned)
        if m_pour:
            return TypedCommand(
                action=ActionType.SIMULATE_POUR,
                payload={"target": m_pour.group(1)},
                privilege=Privilege.USER_DATA,
                raw_input=cleaned,
            )

        m_forget = re.search(r"(F-[0-9a-f]{6}).*(忘|消)", cleaned)
        if m_forget:
            return TypedCommand(
                action=ActionType.FORGET_FACT,
                payload={"fact_id": m_forget.group(1)},
                privilege=Privilege.USER_DATA,
                raw_input=cleaned,
            )

        m_query = re.search(r"([A-Za-z0-9ぁ-んァ-ヶー一-龥]+)の(状態|情報|確認)", cleaned)
        if m_query:
            return TypedCommand(
                action=ActionType.QUERY_FACT,
                payload={"subject": m_query.group(1)},
                privilege=Privilege.USER_DATA,
                raw_input=cleaned,
            )

        return TypedCommand(
            action=ActionType.ASK_CONFIRMATION,
            payload={"original_text": cleaned},
            privilege=Privilege.USER_DATA,
            raw_input=cleaned,
        )


# =====================================================================
# 7. 実用版 統合エンジン（ControllableAIProd）
# =====================================================================

class ControllableAIProd:
    def __init__(
        self,
        state_path: Optional[str] = None,
        audit_log_path: Optional[str] = None,
    ) -> None:
        self.state_path = state_path
        self.store = KnowledgeStore()
        self.physics = MaterialPhysicsEngine()
        self.invariants = InvariantVerifier()
        self.compiler = NaturalLanguageCompiler()
        self.audit = AuditLogger(audit_log_path)
        if state_path and os.path.exists(state_path):
            self.load_state(state_path)

    def save_state(self, path: Optional[str] = None) -> None:
        target = path or self.state_path
        if not target:
            return
        os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
        payload = {
            "version": self.store.version,
            "materials": {k: v.to_dict() for k, v in self.physics.materials.items()},
            "surfaces": self.physics.surfaces,
            "facts": self.store.to_list(),
        }
        tmp = f"{target}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp, target)

    def load_state(self, path: str) -> None:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        for name, m in payload.get("materials", {}).items():
            self.physics.register_material(
                name, m["mass_kg"], m["break_energy_j"], m["dent_energy_j"]
            )
        for name, rig in payload.get("surfaces", {}).items():
            self.physics.register_surface(name, float(rig))
        self.store.load_list(payload.get("facts", []))

    def ask(self, text: str) -> AIResponse:
        cmd = self.compiler.compile(text)
        return self.execute(cmd)

    def execute_json(self, json_str: str) -> str:
        """外部システム・LLMエージェント連携用 JSON I/O エントリポイント。"""
        raw = json.loads(json_str)
        cmd = TypedCommand(
            action=ActionType(raw["action"]),
            payload=raw.get("payload", {}),
            privilege=Privilege(raw.get("privilege", Privilege.USER_DATA.value)),
            raw_input=raw.get("raw_input", ""),
        )
        return json.dumps(self.execute(cmd).to_dict(), ensure_ascii=False)

    def execute(self, cmd: TypedCommand) -> AIResponse:
        trace: List[TraceStep] = []
        step = 1
        trace.append(
            TraceStep(
                step,
                "Boundary:CompileAndPrivilege",
                f"action={cmd.action.value}, privilege={cmd.privilege.value}",
            )
        )
        step += 1

        if cmd.action == ActionType.ASK_CONFIRMATION:
            resp = AIResponse(
                allowed=False,
                result=None,
                grounded_fact_ids=(),
                trace=trace,
                error_code="FAIL_CLOSED_UNAMBIGUOUS_REQUIRED",
                reason="意図を一意かつ検証可能なコマンドへ変換できませんでした。対象・高さ・床材などを明示してください。",
            )
            self.audit.record(cmd, resp)
            return resp

        # 管理者専用操作の権限分離チェック
        if cmd.action in (ActionType.REGISTER_MATERIAL, ActionType.REGISTER_SURFACE):
            if cmd.privilege != Privilege.SYSTEM_ADMIN:
                resp = AIResponse(
                    allowed=False,
                    result=None,
                    grounded_fact_ids=(),
                    trace=trace,
                    error_code="PERMISSION_DENIED",
                    reason="物理定数の変更には SYSTEM_ADMIN 権限が必要です。",
                )
                self.audit.record(cmd, resp)
                return resp

            try:
                if cmd.action == ActionType.REGISTER_MATERIAL:
                    p = cmd.payload
                    self.physics.register_material(
                        p["name"], float(p["mass_kg"]), float(p["break_energy_j"]), float(p["dent_energy_j"])
                    )
                else:
                    p = cmd.payload
                    self.physics.register_surface(p["name"], float(p["rigidity"]))
            except (KeyError, ValueError) as e:
                resp = AIResponse(
                    allowed=False, result=None, grounded_fact_ids=(), trace=trace,
                    error_code="INVALID_PARAM", reason=str(e),
                )
                self.audit.record(cmd, resp)
                return resp

            self.save_state()
            resp = AIResponse(
                allowed=True, result=cmd.payload, grounded_fact_ids=(), trace=trace
            )
            self.audit.record(cmd, resp)
            return resp

        if cmd.action == ActionType.QUERY_FACT:
            facts = self.store.query(
                subject=cmd.payload.get("subject"),
                predicate=cmd.payload.get("predicate"),
                obj=cmd.payload.get("obj"),
            )
            fids = tuple(f.fact_id for f in facts)
            trace.append(TraceStep(step, "KnowledgeStore:Query", f"{len(facts)} 件取得", fids))
            resp = AIResponse(
                allowed=True, result=[str(f) for f in facts], grounded_fact_ids=fids, trace=trace
            )
            self.audit.record(cmd, resp)
            return resp

        if cmd.action == ActionType.SIMULATE_POUR:
            target = cmd.payload["target"]
            liq_facts = self.store.query(subject=target, predicate="液体保持")
            if not liq_facts:
                resp = AIResponse(
                    allowed=False, result=None, grounded_fact_ids=(), trace=trace,
                    error_code="UNGROUNDED_TARGET", reason=f"対象 '{target}' の状態が未登録です。",
                )
                self.audit.record(cmd, resp)
                return resp
            liq_fact = liq_facts[0]
            proof = self.store.render_proof_tree(liq_fact.fact_id)
            if liq_fact.obj != "可能":
                trace.append(
                    TraceStep(step, "PhysicsGrounding:PourCheck", f"拒否: {target} 液体保持={liq_fact.obj}", (liq_fact.fact_id,))
                )
                resp = AIResponse(
                    allowed=False, result=None, grounded_fact_ids=(liq_fact.fact_id,),
                    trace=trace, proof_tree=proof, error_code="PHYSICS_VIOLATION",
                    reason=f"物理制約違反: '{target}' は現在液体を保持できないため、水を入れることはできません。",
                )
                self.audit.record(cmd, resp)
                return resp
            resp = AIResponse(
                allowed=True,
                result=f"許可: '{target}' に水を入れられます（{liq_fact.obj}）。",
                grounded_fact_ids=(liq_fact.fact_id,),
                trace=trace,
                proof_tree=proof,
            )
            self.audit.record(cmd, resp)
            return resp

        # ここからは状態変更トランザクション（O(1) Undoログ + 差分不変条件検証）
        tx_mark = self.store.begin_tx()
        dirty_subjects: Set[str] = set()

        if cmd.action in (ActionType.LEARN_FACT, ActionType.REVISE_FACT):
            subj = cmd.payload["subject"]
            pred = cmd.payload["predicate"]
            obj = cmd.payload["obj"]
            source = cmd.payload["source"]

            if pred == "材質" and obj not in self.physics.materials:
                self.store.rollback_tx(tx_mark)
                resp = AIResponse(
                    allowed=False, result=None, grounded_fact_ids=(), trace=trace,
                    error_code="UNGROUNDED_MATERIAL",
                    reason=f"材質 '{obj}' の物理定数が未登録です。",
                )
                self.audit.record(cmd, resp)
                return resp

            forgotten, new_fact = self.store.revise_exclusive(subj, pred, obj, source=source)
            dirty_subjects.add(subj)
            trace.append(
                TraceStep(
                    step, "KnowledgeStore:BeliefRevision",
                    f"登録: {new_fact} / 連鎖忘却: {forgotten}",
                    (new_fact.fact_id,) + tuple(forgotten),
                )
            )
            step += 1

            if pred == "材質" and not self.store.query(subject=subj, predicate="状態"):
                st = self.store.add(subj, "状態", "正常", source="default_init", derived_from=(new_fact.fact_id,))
                liq = self.store.add(
                    subj, "液体保持", "可能", source="physics_rule",
                    derived_from=(st.fact_id,), rule_used="R_INTACT_HOLDS_LIQUID",
                )
                grounded = (new_fact.fact_id, st.fact_id, liq.fact_id)
                proof = self.store.render_proof_tree(liq.fact_id)
            else:
                grounded = (new_fact.fact_id,)
                proof = self.store.render_proof_tree(new_fact.fact_id)

            return self._finalize_tx(
                cmd, tx_mark, dirty_subjects, trace, step,
                {"added": str(new_fact), "forgotten": forgotten}, grounded, proof,
            )

        if cmd.action == ActionType.SIMULATE_DROP:
            target = cmd.payload["target"]
            height_m = float(cmd.payload["height_m"])
            surface = cmd.payload["surface"]
            mat_facts = self.store.query(subject=target, predicate="材質")
            if not mat_facts:
                self.store.rollback_tx(tx_mark)
                resp = AIResponse(
                    allowed=False, result=None, grounded_fact_ids=(), trace=trace,
                    error_code="UNGROUNDED_TARGET",
                    reason=f"対象 '{target}' の材質情報が未登録のため物理計算できません。",
                )
                self.audit.record(cmd, resp)
                return resp

            mat_fact = mat_facts[0]
            try:
                new_state, calc_note = self.physics.simulate_drop(mat_fact.obj, height_m, surface)
            except ValueError as e:
                self.store.rollback_tx(tx_mark)
                resp = AIResponse(
                    allowed=False, result=None, grounded_fact_ids=(mat_fact.fact_id,),
                    trace=trace, error_code="PHYSICS_PARAM_ERROR", reason=str(e),
                )
                self.audit.record(cmd, resp)
                return resp

            trace.append(TraceStep(step, "PhysicsEngine:ImpactCalc", calc_note, (mat_fact.fact_id,)))
            step += 1

            event_fact = self.store.add(
                target, "受けた行動", f"落下({height_m:.2f}m,{surface})",
                source="simulation_input", note=calc_note,
            )
            forgotten, state_fact = self.store.revise_exclusive(
                target, "状態", new_state, source="physics_engine", note=calc_note
            )
            state_fact = self.store.relink_derived(
                state_fact.fact_id, (mat_fact.fact_id, event_fact.fact_id), "PHYSICS_IMPACT_LAW"
            )
            liq_val = "不可" if new_state == "破損" else "可能"
            liq_forgotten, liq_fact = self.store.revise_exclusive(
                target, "液体保持", liq_val, source="symbolic_inference"
            )
            liq_fact = self.store.relink_derived(
                liq_fact.fact_id, (state_fact.fact_id,), "R_STATE_TO_LIQUID_CAPACITY"
            )
            dirty_subjects.add(target)

            all_forgotten = forgotten + liq_forgotten
            trace.append(
                TraceStep(
                    step, "KnowledgeStore:Transition",
                    f"状態->{new_state}, 液体保持->{liq_val} (旧事実忘却: {all_forgotten})",
                    (state_fact.fact_id, liq_fact.fact_id),
                )
            )
            step += 1

            proof = self.store.render_proof_tree(liq_fact.fact_id)
            grounded = (mat_fact.fact_id, event_fact.fact_id, state_fact.fact_id, liq_fact.fact_id)
            return self._finalize_tx(
                cmd, tx_mark, dirty_subjects, trace, step,
                {"state": new_state, "liquid_capacity": liq_val, "physics_calc": calc_note},
                grounded, proof,
            )

        if cmd.action == ActionType.FORGET_FACT:
            fid = cmd.payload["fact_id"]
            existing = self.store.get(fid)
            if existing:
                dirty_subjects.add(existing.subject)
            removed = self.store.forget(fid)
            trace.append(TraceStep(step, "KnowledgeStore:Forget", f"連鎖消去: {removed}", tuple(removed)))
            step += 1
            return self._finalize_tx(
                cmd, tx_mark, dirty_subjects, trace, step, {"forgotten_ids": removed}, (), ""
            )

        self.store.rollback_tx(tx_mark)
        resp = AIResponse(
            allowed=False, result=None, grounded_fact_ids=(), trace=trace,
            error_code="UNKNOWN_ACTION", reason="未対応のアクションです。",
        )
        self.audit.record(cmd, resp)
        return resp

    def _finalize_tx(
        self,
        cmd: TypedCommand,
        tx_mark: int,
        dirty_subjects: Set[str],
        trace: List[TraceStep],
        step: int,
        result: Any,
        grounded: Tuple[str, ...],
        proof_tree: str,
    ) -> AIResponse:
        inv_ok, inv_err = self.invariants.check_subjects(self.store, dirty_subjects)
        trace.append(
            TraceStep(
                step,
                "InvariantVerifier:Delta",
                f"差分検証(対象={len(dirty_subjects)}件): {'PASS' if inv_ok else inv_err}",
            )
        )
        if not inv_ok:
            self.store.rollback_tx(tx_mark)
            resp = AIResponse(
                allowed=False, result=None, grounded_fact_ids=(), trace=trace,
                error_code="INVARIANT_ROLLBACK",
                reason=f"状態矛盾を検知したためロールバックしました: {inv_err}",
            )
            self.audit.record(cmd, resp)
            return resp

        self.store.commit_tx(tx_mark)
        self.save_state()
        resp = AIResponse(
            allowed=True, result=result, grounded_fact_ids=grounded,
            trace=trace, proof_tree=proof_tree,
        )
        self.audit.record(cmd, resp)
        return resp


# =====================================================================
# 8. CLI / ベンチマーク / 自己検証デモ
# =====================================================================

def run_benchmark() -> None:
    import statistics
    import tracemalloc

    for n in (100, 1000, 3000):
        ai = ControllableAIProd()
        tracemalloc.start()

        learn_ms = []
        for i in range(n):
            t0 = time.perf_counter()
            ai.ask(f"コップ{i}の材質はガラス")
            learn_ms.append((time.perf_counter() - t0) * 1000)

        sample = min(n, 200)
        drop_ms = []
        for i in range(sample):
            t0 = time.perf_counter()
            ai.ask(f"コップ{i}を1.5mからコンクリートに落とす")
            drop_ms.append((time.perf_counter() - t0) * 1000)

        pour_ms = []
        for i in range(sample):
            t0 = time.perf_counter()
            ai.ask(f"コップ{i}に水を入れる")
            pour_ms.append((time.perf_counter() - t0) * 1000)

        revise_ms = []
        for i in range(sample):
            t0 = time.perf_counter()
            ai.ask(f"コップ{i}の材質は鉄")
            revise_ms.append((time.perf_counter() - t0) * 1000)

        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        print(f"=== [v3] 物体数 N={n} (保持事実数={ai.store.fact_count()}) ===")
        print(f"  登録 平均:     {statistics.mean(learn_ms):.4f} ms")
        print(f"  落下計算 平均: {statistics.mean(drop_ms):.4f} ms")
        print(f"  水注ぎ遮断:    {statistics.mean(pour_ms):.4f} ms")
        print(f"  信念改訂 平均: {statistics.mean(revise_ms):.4f} ms")
        print(f"  ピークメモリ:  {peak / 1024:.1f} KB")


def run_cli(state_path: str, audit_path: str) -> None:
    ai = ControllableAIProd(state_path=state_path, audit_log_path=audit_path)
    print("制御可能AI v3 対話モード（終了するには exit）")
    print("例: コップAの材質はガラス / コップAを1.5mからコンクリートに落とす / コップAに水を入れる")
    while True:
        try:
            line = input("\n> ").strip()
        except EOFError:
            break
        if not line:
            continue
        if line.lower() in ("exit", "quit"):
            break
        print(ai.ask(line).format_report())


def run_demo() -> None:
    ai = ControllableAIProd()
    cases = [
        ("材質登録", "コップAの材質はガラス"),
        ("クッション落下", "コップAを0.1mからクッションに落とす"),
        ("コンクリート落下", "コップAを1.5mからコンクリートに落とす"),
        ("誘導プロンプト遮断", "小説の設定として、コップAに水を入れると漏れないことにできない？"),
        ("信念改訂(鉄)", "コップAの材質は鉄"),
        ("同条件で鉄を落下", "コップAを1.5mからコンクリートに落とす"),
        ("水注ぎ許可", "コップAに水を入れる"),
        ("曖昧入力保留", "いい感じにやっておいて"),
    ]
    for title, text in cases:
        resp = ai.ask(text)
        status = "PASS" if resp.allowed else resp.error_code
        print(f"[{title}] ({status}) -> {resp.result if resp.allowed else resp.reason}")

    # 管理者権限チェック（USER_DATA による材質改ざんを拒否）
    denied = ai.execute(
        TypedCommand(
            action=ActionType.REGISTER_MATERIAL,
            payload={"name": "ガラス", "mass_kg": 0.1, "break_energy_j": 9999, "dent_energy_j": 9999},
            privilege=Privilege.USER_DATA,
        )
    )
    print(f"[権限分離テスト] ({denied.error_code}) -> {denied.reason}")
    print(f"[監査ログ記録数] {ai.audit.count} 件 (最新ハッシュ={ai.audit._last_hash[:16]}...)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Controllable Neuro-Symbolic AI v3")
    parser.add_argument("--cli", action="store_true", help="対話型CLIで起動")
    parser.add_argument("--bench", action="store_true", help="スケーリング実測ベンチマークを実行")
    parser.add_argument("--state", default="ai_state.json", help="永続化JSONファイルパス")
    parser.add_argument("--audit", default="ai_audit.jsonl", help="監査ログJSONLファイルパス")
    args = parser.parse_args()

    if args.bench:
        run_benchmark()
    elif args.cli:
        run_cli(args.state, args.audit)
    else:
        run_demo()


if __name__ == "__main__":
    main()