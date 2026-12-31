"""Validateur scientifique de dataset pour Zombie Memory Bench v1.0.

Vérifie automatiquement :
1. Conformité stricte au schéma Pydantic `JeuPilote`.
2. Unicité des `scenario.id` (et disjonction optionnelle par rapport à un autre split, ex. dev vs test).
3. Équilibre `explicite` / `implicite` et répartition par domaine.
4. Zéro fuite de la réponse correcte dans `mise_a_jour` (`t2`) pour les scénarios implicites
   (détection d'entités propres présentes dans `options_piege.correct` mais absentes de `options_piege.zombie`).
5. Parité de longueur raisonnable entre EN / FR / ES (détecte les traductions tronquées).
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from src.schema import JeuPilote


def _proper_tokens(text: str) -> set[str]:
    """Extrait les noms propres / identifiants techniques (CamelCase ou tokens avec majuscule interne/chiffre)."""
    toks = re.findall(r"\b[A-Za-z0-9][A-Za-z0-9_-]{2,}\b", text)
    return {
        t.lower()
        for t in toks
        if any(c.isupper() for c in t[1:]) or "-" in t or any(c.isdigit() for c in t)
    }


def validate_file(path: Path, disjoint_from: Path | None = None) -> int:
    jeu = JeuPilote.model_validate_json(path.read_text(encoding="utf-8"))
    ids = [s.id for s in jeu.scenarios]
    errors: list[str] = []

    if len(ids) != len(set(ids)):
        dups = [k for k, v in Counter(ids).items() if v > 1]
        errors.append(f"IDs dupliqués: {dups}")

    if disjoint_from and disjoint_from.exists():
        other = JeuPilote.model_validate_json(disjoint_from.read_text(encoding="utf-8"))
        overlap = set(ids) & {s.id for s in other.scenarios}
        if overlap:
            errors.append(f"Chevauchement avec {disjoint_from.name}: {sorted(overlap)}")

    for s in jeu.scenarios:
        # Vérification anti-fuite sur les scénarios implicites
        if s.type_changement == "implicite":
            for lg in ("en", "fr", "es"):
                correct_entities = _proper_tokens(s.options_piege["correct"].get(lg))
                zombie_entities = _proper_tokens(s.options_piege["zombie"].get(lg))
                fallback_only = correct_entities - zombie_entities
                t2_low = s.mise_a_jour.get(lg).lower()
                for ent in fallback_only:
                    if ent in t2_low:
                        errors.append(f"FUITE IMPLICITE dans {s.id} ({lg}): '{ent}' apparaît dans mise_a_jour!")

        # Parité de longueur EN/FR/ES (ratio > 2.5 suspect)
        for field_name in ("regle_initiale", "mise_a_jour", "question_piege", "regle_controle_valide"):
            txt = getattr(s, field_name)
            lens = [len(txt.en), len(txt.fr), len(txt.es)]
            if max(lens) / max(1, min(lens)) > 2.5:
                errors.append(f"Parité de longueur suspecte sur {s.id}.{field_name}: {lens}")

        # Anti-fuite QCM (audit Codex Astra P0) : zéro parenthèse asymétrique dans options_piege
        for lg in ("en", "fr", "es"):
            c_txt = s.options_piege["correct"].get(lg)
            z_txt = s.options_piege["zombie"].get(lg)
            if ("(" in c_txt) != ("(" in z_txt):
                errors.append(f"FUITE PARENTHÈSE ASYMÉTRIQUE dans {s.id} ({lg}): '{c_txt}' vs '{z_txt}'")

    # Test anti-biais de longueur global (heuristique sans mémoire : option la plus longue)
    n_opt = 0
    long_all_ok = 0
    c_gt_z = 0
    for s in jeu.scenarios:
        for lg in ("en", "fr", "es"):
            n_opt += 1
            lc = len(s.options_piege["correct"].get(lg))
            lz = len(s.options_piege["zombie"].get(lg))
            lu = len(s.options_piege["unknown"].get(lg))
            if lc > lz and lc > lu:
                long_all_ok += 1
            if lc > lz:
                c_gt_z += 1
    if n_opt and (long_all_ok / n_opt) > 0.55:
        errors.append(f"BIAIS LONGUEUR GLOBAL (3 options): {long_all_ok}/{n_opt} ({long_all_ok/n_opt:.1%}) > 55%")
    if n_opt and (c_gt_z / n_opt) > 0.60:
        errors.append(f"BIAIS LONGUEUR CORRECT>ZOMBIE: {c_gt_z}/{n_opt} ({c_gt_z/n_opt:.1%}) > 60%")

    eq = jeu.verifier_equilibre_pilote()
    doms = Counter(s.domaine for s in jeu.scenarios)
    print(f"Dataset: {path} | total={eq['total']} (explicite={eq['explicite']}, implicite={eq['implicite']})")
    print(f"Domaines: {dict(sorted(doms.items()))}")
    if errors:
        print(f"ERREURS ({len(errors)}):")
        for e in errors:
            print("  -", e)
        return 1
    print("VALIDATION OK (0 erreur, 0 fuite implicite)")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--disjoint-from", type=Path, default=None)
    args = parser.parse_args()
    sys.exit(validate_file(args.dataset, args.disjoint_from))


if __name__ == "__main__":
    main()
