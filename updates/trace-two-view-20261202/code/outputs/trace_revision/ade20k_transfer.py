"""Untuned transfer to the official ADE20K validation split."""
from pathlib import Path
import json
import re
import sys

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
DATA = ROOT/"data/ade20k/ADEChallengeData2016"
sys.path.insert(0,str(OUT.parent/"quality_only_supplement"))
import evaluate
from trace_ovss.data import datasets
from trace_ovss.data.vocabulary import BenchmarkVocabulary

CONFIG = dict(
    dataset="ADE20KDataset", data_dir=DATA, data_subdir="ade20k/ADEChallengeData2016",
    resize=(224,224), patch_size=(224,224), patch_stride=112,
    batch_size=4, trace_view_batch_size=8, trace_max_regions=8,
    lr=.001, steps=10, class_extensions=False,
)


def official_classes():
    source = DATA/"objectInfo150.txt"
    names=[]
    for line in source.read_text().splitlines():
        match=re.match(r"^\s*(\d+)\s+\S+\s+\S+\s+\S+\s+(.+)$",line)
        if match is None:
            continue
        assert int(match.group(1))==len(names)+1
        names.append(re.split(r"[,;]",match.group(2),1)[0].strip())
    assert len(names)==150 and len(set(names))==150
    return tuple(names)


def configure():
    classes=official_classes()
    data_name=CONFIG["dataset"]
    datasets.DATASET_SPECS[data_name]=datasets.DatasetSpec(
        "images/validation","annotations/validation",".jpg",".png",reduce_zero_label=True
    )
    datasets.load_vocabulary=lambda name: BenchmarkVocabulary(classes,classes,tuple(range(150)))
    evaluate.best_config=lambda dataset,data_root:CONFIG.copy()
    evaluate.class_roles_for=lambda name,labels: ("stuff",)*len(labels)
    evaluate.COUNTS["ade20k"]=2000


def run():
    configure()
    evaluate.OUT=OUT/"transfer_study"
    args=evaluate.parse_args()
    assert args.dataset=="ade20k" and args.lr is None and args.steps is None
    assert args.batch_size is None and args.sample_episodes is None and args.max_regions is None
    assert not args.cohort and args.episode_seed is None
    evaluate.run(args)


if __name__=="__main__":
    run()
