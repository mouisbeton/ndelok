"""Test ndelok.inventory."""

import os

from ndelok.inventory import format_report, InventoryCounter, load_inventory
import pytest

INVENTORY = """
dictionary: DICT_4X4_50
totals: {red_barrel: 2, small_crate: 1}
tags:
- {id: 0, item: red_barrel}
- {id: 1, item: red_barrel}
- {id: 2, item: small_crate}
"""


@pytest.fixture
def inventory(tmp_path):
    path = tmp_path / 'inventory.yaml'
    path.write_text(INVENTORY)
    return load_inventory(str(path))


def test_load(inventory):
    items, totals = inventory
    assert items == {0: 'red_barrel', 1: 'red_barrel', 2: 'small_crate'}
    assert totals == {'red_barrel': 2, 'small_crate': 1}


def test_counts_each_tag_once_after_min_sightings(inventory):
    counter = InventoryCounter(*inventory, min_sightings=3)
    assert [counter.add(0) for _ in range(5)] == [False, False, True,
                                                  False, False]
    counter.add(2)  # seen only once: not counted
    report = counter.report()
    assert report['found'] == 1 and report['total'] == 3
    assert report['items']['red_barrel'] == {
        'found': 1, 'total': 2, 'missing': [1]}
    assert report['items']['small_crate']['missing'] == [2]


def test_unknown_ids(inventory):
    counter = InventoryCounter(*inventory, min_sightings=1)
    counter.add(42)
    assert counter.report()['unknown_ids'] == [42]
    assert 'unknown ids: [42]' in format_report(counter.report())


def test_real_inventory_file():
    path = os.path.join(os.path.dirname(__file__), '..', '..', '..',
                        'sim', 'config', 'inventory.yaml')
    if not os.path.exists(path):
        pytest.skip('sim/config/inventory.yaml not found')
    items, totals = load_inventory(path)
    assert sum(totals.values()) == len(items)
