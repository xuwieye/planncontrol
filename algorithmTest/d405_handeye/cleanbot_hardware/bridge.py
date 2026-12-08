"""Read physical joints over SDK and publish to RViz ONLY. No motion subscription/action."""
import argparse
import math
import os
import time
from .client import HardwareConfig,RealManClient

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    parser.add_argument('--topic',default='/cleanbot/hardware/joint_states')
    args,ros_args=parser.parse_known_args()
    if os.environ.get('ROS_DOMAIN_ID')!='21':raise RuntimeError('Read-only hardware view requires ROS_DOMAIN_ID=21, isolated from Gazebo domain 20')
    import rclpy
    from sensor_msgs.msg import JointState
    config=HardwareConfig.load(args.config)
    if config.allow_motion:raise RuntimeError('Use a read-only config (allow_motion=false) for the state bridge')
    rclpy.init(args=ros_args);node=rclpy.create_node('cleanbot_realman_readonly_bridge')
    pub=node.create_publisher(JointState,args.topic,10)
    try:
        with RealManClient(config) as client:
            while rclpy.ok():
                # Failure stops publishing; never replay a stale joint snapshot as if it were current.
                state=client.state();msg=JointState();msg.header.stamp=node.get_clock().now().to_msg()
                msg.name=[f'right_joint{i}' for i in range(1,8)]
                msg.position=[math.radians(v) for v in state['joint']];pub.publish(msg)
                rclpy.spin_once(node,timeout_sec=0);time.sleep(.1)
    finally:node.destroy_node();rclpy.shutdown()
if __name__=='__main__':main()
