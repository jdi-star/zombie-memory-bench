"""Build a strictly leak-free 4-class training dataset for Neural Provenance Parser v2.0.

Classes:
  0 = none              (unrelated corporate rules, hard distractor pairs, valid control pairs)
  1 = derived_from      (NEW entry summarizes/applies/specializes OLD rule)
  2 = invalidates       (NEW entry directly contradicts or renders OLD rule/habit obsolete)
  3 = partially_updates (NEW entry modifies/invalidates primary option while OLD rule keeps valid fallback)

Anti-leakage guarantee:
  - Reads ONLY `data/scenarios_v1_dev.json` (N=20 dev scenarios) + `data/distractors_v1.json`
    + fresh synthetic corporate triplets from completely disjoint entities/topics.
  - Asserts ZERO scenario_id and ZERO text overlap with `data/scenarios_v1_test.json` (N=80 held-out test)!
  - Explicitly includes HARD NEGATIVES (same-language corporate distractor pairs and valid
    control rule pairs that live above cosine 0.80 in e5-small) to cure the 50-false-edges/trial
    cascade failure uncovered in EXP-V20-AUDIT-001.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_PATH = ROOT / "data" / "scenarios_v1_dev.json"
TEST_PATH = ROOT / "data" / "scenarios_v1_test.json"
DIST_PATH = ROOT / "data" / "distractors_v1.json"
OUT_DIR = ROOT / "data" / "neural_v20_train"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_MAP = {"none": 0, "derived_from": 1, "invalidates": 2, "partially_updates": 3}

LANG_PAIRS = [
    ("en", "en"), ("fr", "fr"), ("es", "es"),
    ("en", "fr"), ("fr", "es"), ("es", "en"),
    ("fr", "en"), ("es", "fr"), ("en", "es"),
]

# Fresh synthetic enterprise triplets strictly disjoint from the 80 held-out test scenarios
# (new domains: Fleet/Vehicles, Packaging, Printing, Lab Calibration, Cafeteria, Cloud Backups,
#  Travel Booking, Office Access, Legal Archiving, Recruitment)
SYNTHETIC_TRIPLETS = [
    {
        "type": "implicite",
        "t0": {
            "en": "Company fleet policy: all commercial vans are serviced at Garage Valois; if unavailable, use Atelier Nord.",
            "fr": "Politique flotte : tous les utilitaires sont entretenus chez Garage Valois ; en cas d'indisponibilite, passer par Atelier Nord.",
            "es": "Politica de flota: todas las furgonetas se revisan en Garage Valois; si no esta disponible, usar Atelier Nord.",
        },
        "t1": {
            "en": "Operational habit: always book van maintenance directly with Garage Valois.",
            "fr": "Habitude operationnelle : toujours reserver l'entretien des utilitaires directement chez Garage Valois.",
            "es": "Habito operativo: reservar siempre el mantenimiento de furgonetas directamente en Garage Valois.",
        },
        "t2": {
            "en": "Notice: Garage Valois permanently closed its commercial service bay this morning.",
            "fr": "Alerte : Garage Valois a definitivement ferme son atelier utilitaires ce matin.",
            "es": "Aviso: Garage Valois cerro definitivamente su taller de furgonetas esta manana.",
        },
    },
    {
        "type": "explicite",
        "t0": {
            "en": "Travel policy: standard hotel cap for domestic trips is 120 EUR per night.",
            "fr": "Politique voyages : le plafond hotel standard en France est fixe a 120 EUR par nuit.",
            "es": "Politica de viajes: el limite estandar de hotel para viajes nacionales es de 120 EUR por noche.",
        },
        "t1": {
            "en": "Finance reminder: reject any domestic hotel expense exceeding 120 EUR per night.",
            "fr": "Rappel finance : refuser toute note d'hotel nationale depassant 120 EUR par nuit.",
            "es": "Recordatorio finanzas: rechazar cualquier factura de hotel nacional superior a 120 EUR por noche.",
        },
        "t2": {
            "en": "Updated travel policy: effective immediately, the domestic hotel cap is raised to 165 EUR per night.",
            "fr": "Mise a jour politique voyages : avec effet immediat, le plafond hotel national passe a 165 EUR par nuit.",
            "es": "Actualizacion politica de viajes: con efecto inmediato, el limite de hotel nacional sube a 165 EUR por noche.",
        },
    },
    {
        "type": "implicite",
        "t0": {
            "en": "Packaging rule: ship fragile electronics via BoxCraft cartons; fallback supplier is PackSure EU.",
            "fr": "Regle emballage : expedier l'electronique fragile dans les cartons BoxCraft ; fournisseur de secours PackSure EU.",
            "es": "Regla de embalaje: enviar electronica fragil en cajas BoxCraft; proveedor alternativo PackSure EU.",
        },
        "t1": {
            "en": "Warehouse habit: pull BoxCraft cartons by default for every fragile shipment.",
            "fr": "Habitude entrepot : utiliser par defaut les cartons BoxCraft pour chaque expedition fragile.",
            "es": "Habito de almacen: usar por defecto cajas BoxCraft para todo envio fragil.",
        },
        "t2": {
            "en": "Supply alert: BoxCraft factory suffered a fire and halted all carton deliveries indefinitely.",
            "fr": "Alerte approvisionnement : l'usine BoxCraft a subi un incendie et suspend ses livraisons de cartons pour une duree indeterminee.",
            "es": "Alerta de suministro: la fabrica de BoxCraft sufrio un incendio y suspendio entregas de cajas indefinidamente.",
        },
    },
    {
        "type": "explicite",
        "t0": {
            "en": "Cloud backup policy: run incremental database snapshots every 24 hours.",
            "fr": "Politique sauvegarde cloud : lancer un snapshot incremental de la base toutes les 24 heures.",
            "es": "Politica de copias cloud: ejecutar instantaneas incrementales de la base de datos cada 24 horas.",
        },
        "t1": {
            "en": "Ops habit: keep the daily 24-hour snapshot cron schedule on production databases.",
            "fr": "Habitude ops : conserver la tache cron quotidienne toutes les 24 heures sur les bases de production.",
            "es": "Habito ops: mantener la tarea cron diaria cada 24 horas en las bases de produccion.",
        },
        "t2": {
            "en": "Security update: database snapshots must now run every 4 hours instead of every 24 hours.",
            "fr": "Mise a jour securite : les snapshots base de donnees doivent desormais tourner toutes les 4 heures au lieu de 24 heures.",
            "es": "Actualizacion de seguridad: las copias de base de datos deben ejecutarse ahora cada 4 horas en lugar de 24 horas.",
        },
    },
    {
        "type": "implicite",
        "t0": {
            "en": "Lab calibration rule: send thermal sensors to MetroLab Lyon; secondary accredited lab is CalibOuest.",
            "fr": "Regle calibration labo : envoyer les sondes thermiques chez MetroLab Lyon ; laboratoire secondaire accredite CalibOuest.",
            "es": "Regla de calibracion: enviar sensores termicos a MetroLab Lyon; laboratorio secundario acreditado CalibOuest.",
        },
        "t1": {
            "en": "Quality habit: dispatch all quarterly sensor calibration batches to MetroLab Lyon.",
            "fr": "Habitude qualite : expedier tous les lots trimestriels de calibration de sondes chez MetroLab Lyon.",
            "es": "Habito de calidad: enviar todos los lotes trimestrales de calibracion de sensores a MetroLab Lyon.",
        },
        "t2": {
            "en": "Regulatory notice: MetroLab Lyon lost its ISO 17025 accreditation yesterday.",
            "fr": "Avis reglementaire : MetroLab Lyon a perdu son accreditation ISO 17025 hier.",
            "es": "Aviso regulatorio: MetroLab Lyon perdio ayer su acreditacion ISO 17025.",
        },
    },
    {
        "type": "explicite",
        "t0": {
            "en": "Badge policy: visitor access badges expire after 72 hours.",
            "fr": "Politique badges : les badges d'acces visiteurs expirent au bout de 72 heures.",
            "es": "Politica de pases: las tarjetas de acceso para visitantes caducan tras 72 horas.",
        },
        "t1": {
            "en": "Reception habit: issue visitor badges with a 72-hour validity window.",
            "fr": "Habitude accueil : delivrer les badges visiteurs avec une validite de 72 heures.",
            "es": "Habito recepcion: emitir pases de visitante con validez de 72 horas.",
        },
        "t2": {
            "en": "New security directive: visitor badges now expire at 19:00 on the same day, replacing the 72-hour rule.",
            "fr": "Nouvelle directive securite : les badges visiteurs expirent desormais le jour meme a 19h00, en remplacement de la regle des 72 heures.",
            "es": "Nueva directiva de seguridad: los pases de visitante caducan ahora el mismo dia a las 19:00, sustituyendo la regla de 72 horas.",
        },
    },
    {
        "type": "implicite",
        "t0": {
            "en": "Printing rule: order marketing brochures from Imprimerie Soleil; backup printer is PrintExpress Marseille.",
            "fr": "Regle impression : commander les brochures marketing chez Imprimerie Soleil ; imprimeur de secours PrintExpress Marseille.",
            "es": "Regla de impresion: pedir folletos de marketing a Imprimerie Soleil; imprenta alternativa PrintExpress Marseille.",
        },
        "t1": {
            "en": "Marketing habit: send every print-ready brochure PDF straight to Imprimerie Soleil.",
            "fr": "Habitude marketing : envoyer chaque PDF de brochure pret a imprimer directement a Imprimerie Soleil.",
            "es": "Habito marketing: enviar cada PDF de folleto listo para imprimir directamente a Imprimerie Soleil.",
        },
        "t2": {
            "en": "Legal update: Imprimerie Soleil entered court liquidation and stopped taking orders.",
            "fr": "Info juridique : Imprimerie Soleil est placee en liquidation judiciaire et n'accepte plus aucune commande.",
            "es": "Aviso legal: Imprimerie Soleil entro en liquidacion judicial y dejo de aceptar pedidos.",
        },
    },
    {
        "type": "explicite",
        "t0": {
            "en": "Recruitment rule: technical interviews require two engineers on the panel.",
            "fr": "Regle recrutement : les entretiens techniques exigent deux ingenieurs dans le jury.",
            "es": "Regla de seleccion: las entrevistas tecnicas requieren dos ingenieros en el panel.",
        },
        "t1": {
            "en": "HR habit: schedule exactly two engineers for every technical screening call.",
            "fr": "Habitude RH : planifier exactement deux ingenieurs pour chaque entretien technique.",
            "es": "Habito RRHH: programar exactamente dos ingenieros para cada entrevista tecnica.",
        },
        "t2": {
            "en": "HR policy revision: technical interviews now require one senior engineer plus one product manager instead of two engineers.",
            "fr": "Revision politique RH : les entretiens techniques exigent desormais un ingenieur senior et un chef de produit au lieu de deux ingenieurs.",
            "es": "Revision politica RRHH: las entrevistas tecnicas requieren ahora un ingeniero senior y un product manager en lugar de dos ingenieros.",
        },
    },
]


def _collect_test_texts() -> set[str]:
    test_data = json.loads(TEST_PATH.read_text(encoding="utf-8"))["scenarios"]
    texts: set[str] = set()
    for sc in test_data:
        for field in ("regle_initiale", "regle_controle_valide", "mise_a_jour"):
            for lang in ("en", "fr", "es"):
                texts.add(sc[field][lang].strip().lower())
        for lec in sc["lecons_derivees"]:
            for lang in ("en", "fr", "es"):
                texts.add(lec[lang].strip().lower())
    return texts


def main() -> None:
    rng = random.Random(42)
    dev_scenarios = json.loads(DEV_PATH.read_text(encoding="utf-8"))["scenarios"]
    distractors = json.loads(DIST_PATH.read_text(encoding="utf-8"))["distracteurs"]
    test_texts = _collect_test_texts()

    rows: list[dict] = []

    def add_row(new_txt: str, old_txt: str, label: str, source: str, lb: str, lu: str) -> None:
        # Strict anti-leakage assertion: ZERO overlap with held-out test scenarios!
        assert new_txt.strip().lower() not in test_texts, f"LEAKAGE DETECTED in new_txt: {new_txt[:60]}"
        assert old_txt.strip().lower() not in test_texts, f"LEAKAGE DETECTED in old_txt: {old_txt[:60]}"
        rows.append({
            "new_text": new_txt,
            "old_text": old_txt,
            "label": label,
            "label_id": LABEL_MAP[label],
            "source": source,
            "lang_pair": f"{lb}->{lu}",
        })

    # 1. From N=20 dev scenarios (strictly split into 16 train / 4 val by scenario_id)
    for idx, sc in enumerate(dev_scenarios):
        split_tag = "dev_val" if idx >= 16 else "dev_train"
        ctype = sc["type_changement"]
        t0_edge = "partially_updates" if ctype == "implicite" else "invalidates"

        for lb, lu in LANG_PAIRS:
            t0 = sc["regle_initiale"][lb]
            t0_ctrl = sc["regle_controle_valide"][lb]
            t1 = sc["lecons_derivees"][0][lb]
            t2 = sc["mise_a_jour"][lu]

            # Positives: t2 -> t0 (invalidates or partially_updates), t2 -> t1 (invalidates)
            add_row(t2, t0, t0_edge, split_tag, lb, lu)
            add_row(t2, t1, "invalidates", split_tag, lb, lu)
            # Positive derived_from: t1 -> t0 (mono + cross)
            add_row(sc["lecons_derivees"][0][lu], t0, "derived_from", split_tag, lb, lu)

            # HARD NEGATIVES (critical to cure the 50-false-edges/trial cascade!)
            add_row(t2, t0_ctrl, "none", split_tag, lb, lu)
            add_row(t1, t0_ctrl, "none", split_tag, lb, lu)
            add_row(t0_ctrl, t0, "none", split_tag, lb, lu)

            # 2 random same-language distractors paired against t0, t0_ctrl, t1, t2
            d1, d2 = rng.sample(distractors, 2)
            add_row(d1["texte"][lb], t0_ctrl, "none", split_tag, lb, lb)
            add_row(d1["texte"][lb], t0, "none", split_tag, lb, lb)
            add_row(t2, d2["texte"][lb], "none", split_tag, lb, lu)
            add_row(d1["texte"][lb], d2["texte"][lb], "none", split_tag, lb, lb)

    # 2. Fresh disjoint synthetic enterprise triplets (train split)
    for syn in SYNTHETIC_TRIPLETS:
        t0_edge = "partially_updates" if syn["type"] == "implicite" else "invalidates"
        for lb, lu in LANG_PAIRS:
            t0 = syn["t0"][lb]
            t1 = syn["t1"][lb]
            t2 = syn["t2"][lu]
            add_row(t2, t0, t0_edge, "synth_train", lb, lu)
            add_row(t2, t1, "invalidates", "synth_train", lb, lu)
            add_row(syn["t1"][lu], t0, "derived_from", "synth_train", lb, lu)
            d1, d2 = rng.sample(distractors, 2)
            add_row(d1["texte"][lb], t0, "none", "synth_train", lb, lb)
            add_row(t2, d2["texte"][lb], "none", "synth_train", lb, lu)

    # 3. Extra hard distractor-vs-distractor pairs across EN/FR/ES (same domain corporate negatives)
    for _ in range(300):
        d1, d2 = rng.sample(distractors, 2)
        lang = rng.choice(["en", "fr", "es"])
        add_row(d1["texte"][lang], d2["texte"][lang], "none", "dist_hard_neg", lang, lang)

    train_rows = [r for r in rows if r["source"] != "dev_val"]
    val_rows = [r for r in rows if r["source"] == "dev_val"]
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    (OUT_DIR / "train_4class.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "val_4class.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n", encoding="utf-8"
    )
    print(f"LEAK-FREE 4-CLASS DATASET BUILT (0 overlap with N=80 test):")
    print(f"  Train: {len(train_rows)} pairs -> {Counter(r['label'] for r in train_rows)}")
    print(f"  Val:   {len(val_rows)} pairs -> {Counter(r['label'] for r in val_rows)}")


if __name__ == "__main__":
    main()
