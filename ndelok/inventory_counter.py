"""
inventory_counter: count the stock from tag_detector's detections.

Subscribes:
    /ndelok/detections  std_msgs/String  JSON from tag_detector

Publishes:
    /ndelok/report      std_msgs/String  JSON report, once per second:
        {"items": {"red_barrel": {"found": 18, "total": 20,
                                  "missing": [7, 15]}, ...},
         "found": 36, "total": 38, "unknown_ids": []}

ROS parameters:
    inventory_file  path to inventory.yaml
                    (default ~/fp_copter/sim/config/inventory.yaml)
    min_sightings   images a tag must be seen in before it counts (default 5)
    report_file     where to write the final report on exit; '' = don't
"""

import json
import os
import signal

from ndelok.inventory import format_report, InventoryCounter, load_inventory
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import String


class InventoryCounterNode(Node):
    """ROS node wrapping ndelok.inventory.InventoryCounter."""

    def __init__(self):
        """Load the inventory and set up topics."""
        super().__init__('inventory_counter')
        path = self.declare_parameter(
            'inventory_file',
            os.path.expanduser('~/fp_copter/sim/config/inventory.yaml')).value
        min_sightings = self.declare_parameter('min_sightings', 5).value
        self.report_file = self.declare_parameter('report_file', '').value

        items, totals = load_inventory(os.path.expanduser(path))
        self.counter = InventoryCounter(items, totals, min_sightings)
        self.get_logger().info(
            f'Loaded {len(items)} tags from {path}: {totals}')

        self.create_subscription(
            String, '/ndelok/detections', self.on_detections, 10)
        self.report_pub = self.create_publisher(String, '/ndelok/report', 10)
        self.create_timer(1.0, self.publish_report)

    def on_detections(self, msg):
        """Add the tags of one detections message."""
        try:
            tags = json.loads(msg.data)['tags']
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().warn(f'Bad detections message: {e}')
            return
        for tag in tags:
            tag_id = int(tag['id'])
            if self.counter.add(tag_id):
                item = self.counter.items.get(tag_id, 'UNKNOWN')
                self.get_logger().info(f'New tag {tag_id}: {item}')

    def publish_report(self):
        """Publish the current report."""
        msg = String()
        msg.data = json.dumps(self.counter.report())
        self.report_pub.publish(msg)

    def save_report(self):
        """Print the final report and write it to report_file, if set."""
        report = self.counter.report()
        print(format_report(report), flush=True)
        if self.report_file:
            path = os.path.expanduser(self.report_file)
            with open(path, 'w') as f:
                json.dump(report, f, indent=2)
            print(f'Report written to {path}', flush=True)


def main(args=None):
    """Run the inventory_counter node."""
    rclpy.init(args=args)
    node = InventoryCounterNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # Ctrl-C under ros2 launch arrives twice (terminal + launch): don't
        # let the second one interrupt the cleanup.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.save_report()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
