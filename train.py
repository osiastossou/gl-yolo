"""Train a custom YOLO model built from a YAML architecture definition.

Example:
    python train.py -model ultralytics/cfg/models/11/yolo11-gl-ccp.yaml \
        -data ultralytics/cfg/datasets/DOTAv1.5.yaml -outname runs/yolo11-gl-ccp -epochs 10
"""

import argparse
import os

import torch

from ultralytics import YOLO

# Base pre-trained weights to warm-start a custom architecture from, keyed by YOLO major version.
PRETRAINED_WEIGHTS = {11: "yolo11n.pt", 12: "yolo12n.pt"}


def configure_colab_datasets_dir():
    """On Colab, point Ultralytics' dataset cache at local disk rather than wherever it last landed.

    This repo is cloned onto Drive (so `runs/`/`logs/` survive session disconnects), but letting
    the dataset cache default to a path under that same Drive mount means training reads every
    image through the slow Drive-mounted filesystem, and a session restart can leave a half
    -downloaded dataset there from a prior attempt with no local-disk fallback to recover from.
    Deliberately *not* a notebook cell: that only takes effect if re-run in the right order every
    session, which is exactly the kind of easy-to-forget step that caused that stale half-download.
    """
    if "COLAB_RELEASE_TAG" in os.environ:
        from ultralytics import settings

        settings.update({"datasets_dir": "/content/datasets"})


def get_device():
    """Pick the best available device: CUDA > MPS (Apple Silicon) > TPU (XLA) > CPU."""
    if torch.cuda.is_available():
        return 0
    if torch.backends.mps.is_available():
        return "mps"
    try:
        import torch_xla.core.xla_model as xm

        return xm.xla_device()
    except ImportError:
        return "cpu"


def str2bool(value: str) -> bool:
    """Parse a CLI string as a boolean (argparse's `type=bool` is broken: bool("False") is True)."""
    if value.lower() in ("yes", "true", "t", "1"):
        return True
    if value.lower() in ("no", "false", "f", "0"):
        return False
    raise argparse.ArgumentTypeError(f"Valeur booléenne attendue, reçu: {value!r}")


def main(
    modelpath, data, outname, epochs, imgsz=640, v=11, pretrained=True, resume=False, batch=16, gpu_mem_frac=None,
    nwd_gain=0.0, nwd_c=12.8,
):
    """Train (or resume) a YOLO model built from `modelpath`, on `data`, saving under `outname`."""
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    configure_colab_datasets_dir()
    device = get_device()

    if gpu_mem_frac is not None and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(gpu_mem_frac, device=0)
        print(f"VRAM limitée à {gpu_mem_frac * 100:.0f}% du GPU (partage avec d'autres processus).")

    if resume:
        print("Reprise de l'entraînement à partir du dernier checkpoint.")
        model = YOLO(f"{outname}/weights/last.pt")
        # Ultralytics only honors `resume=True` if the checkpoint still carries its optimizer
        # state + epoch index (`model.ckpt`); a run that already reached its full epoch target
        # has that stripped (its own post-training cleanup), so trying to extend it with a
        # bigger -epochs silently falls back to a *fresh* run on top of the learned weights --
        # new warmup, new cos_lr cycle, no continuity with the epochs already done. Surface that
        # here instead of letting it happen quietly, since it looks identical to a real resume
        # in the console log otherwise.
        ckpt = getattr(model, "ckpt", None) or {}
        if ckpt.get("epoch", -1) < 0 or ckpt.get("optimizer") is None:
            print(
                "ATTENTION: ce checkpoint n'a plus d'état d'optimiseur (training déjà allé au bout de ses "
                "epochs). La reprise va redémarrer un planning LR neuf (nouveau warmup) par-dessus les poids "
                "déjà appris, PAS continuer le cosinus depuis l'ancien epoch -- epochs/temps ne seront pas "
                "comparables en continu avec un run qui n'a jamais été coupé."
            )
    else:
        print(f"Chargement de l'architecture depuis {modelpath}")
        model = YOLO(modelpath)
        if pretrained:
            base_weights = PRETRAINED_WEIGHTS.get(v)
            if base_weights is None:
                raise ValueError(f"Pas de poids pré-entraînés connus pour YOLO v{v}.")
            print(f"Chargement des poids pré-entraînés {base_weights}")
            model = model.load(base_weights)

    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(torch.cuda.get_device_name(0))
        print(f"{torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB VRAM")

    # `outname` encodes project/name, ex: "runs/yolo11-gl-ccp" -> project="runs", name="yolo11-gl-ccp".
    # `project` must be absolute: Ultralytics resolves a *relative* project against its own
    # global `runs_dir` setting (~/Library/Application Support/Ultralytics/settings.json),
    # not against this script's directory -- which silently sends everything to a stale path
    # if that global setting still points at an old clone/location of this repo.
    name = os.path.basename(outname)
    project = os.path.abspath(os.path.dirname(outname) or ".")

    print(f"Début de l'entraînement ({epochs} epochs, imgsz={imgsz})...")
    results = model.train(
        data=data,
        epochs=epochs,
        # ── Résolution & batch ──────────────────────────────────────────
        imgsz=imgsz,
        # 16 par défaut pour tous les modèles (équité de comparaison) ; override possible
        # via -batch pour les modèles trop lourds pour la VRAM disponible (ex: COMBO, qui a
        # 4 têtes de détection + CARAFE + SPPFCSPC_CBAM). Un batch différent de celui des
        # autres runs comparés est une entorse délibérée à l'équité stricte -- à noter
        # explicitement dans le protocole expérimental si vous en avez besoin.
        batch=batch,
        # ── Device ───────────────────────────────────────────────────────
        device=device,
        amp=True,
        # ── Optimiseur ───────────────────────────────────────────────────
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,  # LR final = lr0 × lrf = 0.0001
        momentum=0.937,
        weight_decay=0.0005,
        # ── Scheduler ────────────────────────────────────────────────────
        cos_lr=True,
        # ── Poids de la loss ─────────────────────────────────────────────
        box=7.5,
        cls=0.5,
        dfl=1.5,
        nwd_gain=nwd_gain,
        nwd_c=nwd_c,
        # ── Sauvegarde & suivi ───────────────────────────────────────────
        save=True,
        save_period=50,  # checkpoint toutes les 50 epochs
        plots=True,
        exist_ok=True,
        seed=42,
        resume=resume,
        workers=2,
        name=name,
        project=project,
    )
    print("Entraînement terminé.")

    print("Début de la validation...")
    metrics = model.val()
    print("Métriques de validation :")
    print(metrics)

    return results, metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne un modèle YOLO à partir d'une architecture YAML custom.")
    parser.add_argument("-model", type=str, required=True, help="Chemin vers le YAML d'architecture YOLO")
    parser.add_argument("-data", type=str, required=True, help="Chemin vers le YAML du dataset")
    parser.add_argument("-outname", type=str, required=True, help="project/name de sortie (ex: runs/yolo11-gl-ccp)")
    parser.add_argument("-epochs", type=int, required=True, help="Nombre d'epochs")
    parser.add_argument("-imgsz", type=int, default=640, help="Taille d'image d'entraînement (défaut: 640)")
    parser.add_argument("-batch", type=int, default=16, help="Taille de batch (défaut: 16 ; réduire en cas d'OOM)")
    parser.add_argument("-v", type=int, default=11, choices=[11, 12], help="Version YOLO des poids pré-entraînés (défaut: 11)")
    parser.add_argument("-p", type=str2bool, default=True, help="Charger des poids pré-entraînés (défaut: True)")
    parser.add_argument("-resume", type=str2bool, default=False, help="Reprendre depuis le dernier checkpoint (défaut: False)")
    parser.add_argument(
        "-gpu-mem-frac", type=float, default=None,
        help="Limite la fraction de VRAM utilisable sur le GPU choisi (0-1), pour ne pas monopoliser une GPU "
        "partagée avec d'autres processus. Défaut: aucune limite.",
    )
    parser.add_argument(
        "-nwd-gain", type=float, default=0.0,
        help="Poids (0-1) du mélange Normalized Wasserstein Distance dans l'assignation TAL et la box loss, "
        "pour mieux gérer les petits objets (0 = désactivé, comportement identique à avant). Défaut: 0.0.",
    )
    parser.add_argument(
        "-nwd-c", type=float, default=12.8,
        help="Constante de normalisation NWD -- à baisser pour les datasets à objets très petits (défaut: 12.8).",
    )

    args = parser.parse_args()
    main(
        args.model, args.data, args.outname, args.epochs, args.imgsz, args.v, args.p, args.resume, args.batch,
        args.gpu_mem_frac, args.nwd_gain, args.nwd_c,
    )
