from graphed.core.execution import Partition

from higgs_dna.workflows.dystudies import CoffeaKeyName


def test_part_name_is_the_coffea_partition_key():
    name = CoffeaKeyName({"/data/f.root": "c8bd3d10-9ede-11ee-bac1-cfcce183beef"}, "parquet")
    part = Partition("/data/f.root", "/Events;1", 0, 60779)
    assert name(part) == "c8bd3d10-9ede-11ee-bac1-cfcce183beef_%2FEvents%3B1_0-60779.parquet"
