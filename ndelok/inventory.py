"""Inventory counting from ArUco tag sightings, without ROS."""

import yaml


def load_inventory(path):
    """
    Read inventory.yaml (sim/config/inventory.yaml).

    Return (items, totals): items maps tag id -> item name, totals maps
    item name -> true count.
    """
    with open(path) as f:
        data = yaml.safe_load(f)
    items = {int(tag['id']): tag['item'] for tag in data['tags']}
    totals = dict(data.get('totals') or {})
    if not totals:
        for item in items.values():
            totals[item] = totals.get(item, 0) + 1
    return items, totals


class InventoryCounter:
    """
    Count each tag once, after it has been seen in enough images.

    One tag is seen in many images during a flight, so the count is the
    number of distinct confirmed tag ids, not the number of sightings.
    """

    def __init__(self, items, totals, min_sightings=5):
        """Make a counter for a tag id -> item map and true totals."""
        self.items = items
        self.totals = totals
        self.min_sightings = max(1, int(min_sightings))
        self.sightings = {}

    def add(self, tag_id):
        """Record one sighting. Return True when this confirms the tag."""
        n = self.sightings.get(tag_id, 0) + 1
        self.sightings[tag_id] = n
        return n == self.min_sightings

    def confirmed(self):
        """Return the sorted ids seen at least min_sightings times."""
        return sorted(i for i, n in self.sightings.items()
                      if n >= self.min_sightings)

    def report(self):
        """Return the count per item, missing ids and unknown ids, as a dict."""
        confirmed = self.confirmed()
        items = {}
        for item, total in sorted(self.totals.items()):
            expected = sorted(i for i, it in self.items.items() if it == item)
            found = [i for i in expected if i in confirmed]
            items[item] = {
                'found': len(found),
                'total': total,
                'missing': [i for i in expected if i not in confirmed],
            }
        return {
            'items': items,
            'found': sum(v['found'] for v in items.values()),
            'total': sum(self.totals.values()),
            'unknown_ids': [i for i in confirmed if i not in self.items],
        }


def format_report(report):
    """Return a report from InventoryCounter.report() as readable text."""
    lines = [f"Inventory: {report['found']}/{report['total']} tags found"]
    for item, v in report['items'].items():
        line = f"  {item}: {v['found']}/{v['total']}"
        if v['missing']:
            line += f"  missing {v['missing']}"
        lines.append(line)
    if report['unknown_ids']:
        lines.append(f"  unknown ids: {report['unknown_ids']}")
    return '\n'.join(lines)
