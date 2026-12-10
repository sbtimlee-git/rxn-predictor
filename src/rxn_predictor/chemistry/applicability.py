"""Applicability Domain (AD) assessment via Morgan Fingerprint Tanimoto similarity."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from rxn_predictor.schema import ApplicabilityDomain, ReactionConditions

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def _to_fp(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return _MORGAN_GEN.GetFingerprint(mol)


class ApplicabilityDomainChecker:
    """Assess whether an input reaction falls inside the HTE training domain."""

    def __init__(
        self,
        substrate_smiles: Iterable[str] = (),
        reagent_smiles: Iterable[str] = (),
    ) -> None:
        self.substrate_fps = [fp for s in set(substrate_smiles) if s and (fp := _to_fp(s)) is not None]
        self.reagent_fps = [fp for s in set(reagent_smiles) if s and (fp := _to_fp(s)) is not None]

    @classmethod
    def from_parquet(cls, parquet_path: Path) -> "ApplicabilityDomainChecker":
        """Build lightweight reference fingerprint bank from processed training Parquet."""
        if not parquet_path.exists():
            return cls()
        df = pd.read_parquet(parquet_path)
        substrates: set[str] = set()
        reagents: set[str] = set()

        for col in ["reactants"]:
            if col in df.columns:
                for items in df[col].dropna():
                    substrates.update(str(x) for x in items if x)

        for col in ["catalyst", "ligand", "base", "solvent", "additive"]:
            if col in df.columns:
                for items in df[col].dropna():
                    reagents.update(str(x) for x in items if x)

        return cls(substrate_smiles=substrates, reagent_smiles=reagents)

    @staticmethod
    def _mean_max_tanimoto(query_smiles: list[str], ref_fps: list) -> float:
        if not query_smiles or not ref_fps:
            return 0.0
        scores: list[float] = []
        for smi in query_smiles:
            qfp = _to_fp(smi)
            if qfp is None:
                continue
            sims = DataStructs.BulkTanimotoSimilarity(qfp, ref_fps)
            scores.append(max(sims) if sims else 0.0)
        return float(sum(scores) / len(scores)) if scores else 0.0

    def assess(
        self,
        reactants: list[str],
        conditions: Optional[ReactionConditions] = None,
    ) -> ApplicabilityDomain:
        conditions = conditions or ReactionConditions()
        sub_sim = self._mean_max_tanimoto(reactants, self.substrate_fps)
        reag_list = conditions.all_reagent_smiles()
        reag_sim = self._mean_max_tanimoto(reag_list, self.reagent_fps) if reag_list else 0.5

        combined = 0.65 * sub_sim + 0.35 * reag_sim

        if combined >= 0.65:
            level = "in_domain"
            msg = "학습 도메인 내부 (높은 신뢰도): HTE 학습 기질 및 조건과 구조적 유사도가 높습니다."
        elif combined >= 0.35:
            level = "moderate"
            msg = "부분 외삽 영역 (보통 신뢰도): 일부 신규 기질/조건이 포함되어 불확실성(±std)을 함께 참고하세요."
        else:
            level = "out_of_domain"
            msg = "도메인 외부 (외삽 주의): HTE 학습 기질과 거리가 멉니다. ORD 범용 모델(ReactionT5v2-yield) 사용을 권장합니다."

        return ApplicabilityDomain(
            level=level,
            score=round(combined, 3),
            substrate_similarity=round(sub_sim, 3),
            reagent_similarity=round(reag_sim, 3),
            message=msg,
        )
