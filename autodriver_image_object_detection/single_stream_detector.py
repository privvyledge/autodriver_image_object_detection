"""Single stream detector for object detection with optional tracking."""
import os
import queue
import threading
import time

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.parameter import Parameter
from rcl_interfaces.msg import ParameterDescriptor, ParameterType, SetParametersResult
from sensor_msgs.msg import Image, CompressedImage, CameraInfo
from vision_msgs.msg import Detection2DArray

from autodriver_image_object_detection.base_detector import BaseDetector
from autodriver_image_object_detection.utils.imaging_utils import parse_image_message
from autodriver_image_object_detection.utils.profiling import setup_profiler, apply_profiler_param


class SingleStreamDetector(BaseDetector):
    def __init__(self):
        super().__init__('single_stream_detector')

        # Common params (model, inference, tracking, QoS, etc.)
        self.declare_common_params()

        # Node-specific params
        self.declare_parameter(
            'input_image_topic', 'carla/ego_vehicle/rgb_front/image',
            ParameterDescriptor(type=ParameterType.PARAMETER_STRING,
                                description='Input image topic. Supports all encodings.'))
        self.declare_parameter('input_camera_info_topic', 'carla/ego_vehicle/rgb_front/camera_info')
        self.declare_parameter('input_image_topic_is_compressed', False)
        self.declare_parameter('detection_results_topic', 'yolo/detection_results')
        self.declare_parameter('detection_image_topic', 'yolo/detection_image')
        self.declare_parameter('segmentation_image_topic', 'yolo/segmentation_image')
        self.declare_parameter('segmentation_mask_image_topic', 'yolo/segmentation_mask_image')

        # Read common params into self.*
        self._read_common_params()

        # Read node-specific params
        gp = self.get_parameter
        self.input_image_topic = gp('input_image_topic').get_parameter_value().string_value
        self.input_camera_info_topic = gp('input_camera_info_topic').get_parameter_value().string_value
        self.input_image_topic_is_compressed = gp('input_image_topic_is_compressed').get_parameter_value().bool_value
        self.detection_results_topic = gp('detection_results_topic').get_parameter_value().string_value
        self.detection_image_topic = gp('detection_image_topic').get_parameter_value().string_value
        self.segmentation_image_topic = gp('segmentation_image_topic').get_parameter_value().string_value
        self.segmentation_mask_image_topic = gp('segmentation_mask_image_topic').get_parameter_value().string_value

        # Device + model
        self._setup_device()
        self.load_model()
        self.image_frame_id = None
        self.image_width = None
        self.image_height = None

        # Append /compressed suffixes if needed
        if self.input_image_topic_is_compressed:
            for attr in ('input_image_topic', 'detection_image_topic',
                         'segmentation_image_topic', 'segmentation_mask_image_topic'):
                topic = getattr(self, attr)
                if not topic.endswith('/compressed'):
                    setattr(self, attr, topic + '/compressed')

        # Image message format
        self.image_message_format = 'raw'
        self.image_message_type = Image
        if self.input_image_topic_is_compressed or 'compressed' in self.input_image_topic:
            self.image_message_format = 'compressed'
            self.image_message_type = CompressedImage

        qos_profile = self._build_qos_profile()
        sensor_qos = self._build_sensor_qos_profile()

        # Subscribers
        self.image_sub = self.create_subscription(
            self.image_message_type, self.input_image_topic, self.image_callback, sensor_qos,
            callback_group=self._sub_cb_group)
        # This node publishes pixel-space Detection2DArray and needs no intrinsics: the
        # inference size comes from the frame itself (use_image_dimensions) or the
        # image_dimensions parameter. CameraInfo is stored for consumers that do want it
        # (ROI/undistort work) but is deliberately NOT a precondition for inference --
        # gating on it silently produced zero detections for any source without a
        # CameraInfo publisher (video file, or a bag recorded without the topic).
        self.camera_info_sub = self.create_subscription(
            CameraInfo, self.input_camera_info_topic, self.camera_info_callback, qos_profile,
            callback_group=self._sub_cb_group)

        # Publishers
        self.detection_results_pub = self.create_publisher(
            Detection2DArray, self.detection_results_topic, self.queue_size)

        if self.publish_debug_image:
            self.detection_image_pub = self.create_publisher(
                self.image_message_type, self.detection_image_topic, self.queue_size)
            self.segmentation_image_pub = self.create_publisher(
                self.image_message_type, self.segmentation_image_topic, self.queue_size)
            self.segmentation_mask_image_pub = self.create_publisher(
                self.image_message_type, self.segmentation_mask_image_topic, self.queue_size)
            # Registered with the base class so create_detections_array() can skip
            # rendering when nobody is listening on any of them.
            self._debug_image_pubs = [
                self.detection_image_pub,
                self.segmentation_image_pub,
                self.segmentation_mask_image_pub,
            ]

        self.profiler = setup_profiler(self)

        self.add_on_set_parameters_callback(self.parameter_change_callback)

        # Frames evicted by the drop-oldest queue. MONOTONIC, and written only by
        # image_callback, which is on a MutuallyExclusiveCallbackGroup and therefore
        # single-threaded; the inference thread only reads it and tracks what it has
        # already reported. A read-then-zero across the two threads would silently
        # lose any eviction landing between the load and the store -- and this
        # counter carries the whole explanation for the output rate (30.006 Hz in,
        # 15.65 Hz out, 48% dropped), so an undercount is not cosmetic.
        self._dropped_total = 0
        self._dropped_reported = 0
        self._image_queue = queue.Queue(maxsize=2)
        self._inference_thread = threading.Thread(target=self._inference_worker, daemon=True)
        self._inference_thread.start()

        self.get_logger().info(
            f'single_stream_detector started. '
            f'Subscribing to {self.input_image_topic}. '
            f'Publishing on {self.detection_results_topic}.'
        )

    # ---------------------------------------------------------------- callbacks

    def image_callback(self, msg):
        # Cheap by design: enqueue and return. The work happens on the inference
        # thread, so this callback never blocks the executor. The queue is
        # drop-oldest, and the drop count is the direct measure of how far the
        # source outruns the pipeline -- nothing counted it before.
        if self._image_queue.full():
            try:
                self._image_queue.get_nowait()
                self._dropped_total += 1
            except queue.Empty:
                pass
        try:
            self._image_queue.put_nowait((time.perf_counter(), msg))
        except queue.Full:
            self._dropped_total += 1

    def _inference_worker(self):
        while rclpy.ok():
            try:
                enqueued_at, msg = self._image_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            frame_t0 = time.perf_counter()
            try:
                # Time the frame spent waiting for this thread. A rising queue_wait
                # with a flat frame_total means the source is faster than we are.
                self.profiler.record('queue_wait', (frame_t0 - enqueued_at) * 1000.0)
                total = self._dropped_total
                self.profiler.record_counter('dropped', total - self._dropped_reported)
                self._dropped_reported = total

                with self.profiler.measure('decode'):
                    (cv_image, msg_encoding, image_frame_id, msg_timestamp, msg_fmt,
                     conversion, inverse_conversion, is_color, is_depth,
                     compressed_msg_codec) = parse_image_message(
                        msg, self.bridge, self.image_message_format, logger=self.get_logger())

                if self.imgsz is None:
                    self.image_height, self.image_width = cv_image.shape[:2]
                    if self.use_image_dimensions:
                        new_h = (self.image_height if self.image_height % 32 == 0
                                 else ((self.image_height // 32) + 1) * 32)
                        new_w = (self.image_width if self.image_width % 32 == 0
                                 else ((self.image_width // 32) + 1) * 32)
                        self.imgsz = (new_h, new_w)
                        self.get_logger().info(f'Using image dimensions: {self.imgsz}')
                    else:
                        self.imgsz = list(self.image_dimensions)
                self.inference_dict['imgsz'] = self.imgsz

                if (self.resize_image
                        and (self.image_height, self.image_width) != (self.imgsz[0], self.imgsz[1])):
                    with self.profiler.measure('resize'):
                        cv_image = cv2.resize(cv_image, (self.imgsz[1], self.imgsz[0]))

                with self.profiler.measure("detection"):
                    self.detect_objects(cv_image)
                self.profiler.record_speed(self.results)
                # Ultralytics reports preprocess/inference/postprocess; whatever is
                # left of the call's wall time is the tracker (model.track when
                # track_2d) plus per-call overhead, and is invisible otherwise.
                self.profiler.record_derived(
                    'track_over', minuend='detection',
                    subtrahends=('det_pre', 'det_inf', 'det_post'))

                with self.profiler.measure('msg_build'):
                    detection_msg, detection_image, mask_img = self.parse_results(
                        self.results, msg.header)
                # msg_build minus its own instrumented sub-stages: the actual
                # Detection2DArray construction.
                self.profiler.record_derived(
                    'msg_pack', minuend='msg_build',
                    subtrahends=tuple(k for k in ('msg_plot', 'msg_maskcomp',
                                                  'msg_maskxy', 'msg_axis')
                                      if self.profiler.recorded_this_frame(k)))

                if detection_msg is None:
                    self._flush_frame(frame_t0)
                    continue
                with self.profiler.measure('pub_det'):
                    self.detection_results_pub.publish(detection_msg)
                self._record_e2e_age(msg_timestamp)

                # detection_image is already None when the base class found no
                # subscriber, so this block is normally skipped whole. The
                # _debug_image_pubs test also covers publish_debug_image being
                # switched on at runtime, when the publishers were never created.
                # _debug_render_wanted, not `detection_image is not None`, is the
                # PUBLISH authority: show_image is uncapped and can build an image on
                # a frame the rate cap refused, and that image must not go out. It is
                # applied to each per-topic gate below rather than to this outer one,
                # because the colour-mask window lives inside this block and must
                # keep updating at full rate like the other two.
                publish_ok = self._debug_render_wanted
                if (detection_image is not None and self.publish_debug_image
                        and self._debug_image_pubs and (publish_ok or self.show_image)):
                    # Each topic pays for its own encode, inside its own
                    # subscriber gate: a viewer watching only detection_image
                    # should not pay for the mask and colour-mask encodes.
                    if (publish_ok and self.detection_image_topic
                            and self.detection_image_pub.get_subscription_count() > 0):
                        with self.profiler.measure('dbg_encode'):
                            if conversion is not None:
                                detection_image = cv2.cvtColor(detection_image, inverse_conversion)

                            if self.image_message_format in ('compressed', 'packet'):
                                det_img_msg = self.bridge.cv2_to_compressed_imgmsg(
                                    detection_image, dst_format=compressed_msg_codec)
                            else:
                                det_img_msg = self.bridge.cv2_to_imgmsg(detection_image, encoding=msg_fmt)
                            det_img_msg.header.frame_id = image_frame_id
                            det_img_msg.header.stamp = msg_timestamp
                        with self.profiler.measure('dbg_publish'):
                            self.detection_image_pub.publish(det_img_msg)

                    if (publish_ok and self.segmentation_mask_image_topic
                            and mask_img is not None
                            and self.segmentation_mask_image_pub.get_subscription_count() > 0):
                        with self.profiler.measure('dbg_encode'):
                            if self.image_message_format in ('compressed', 'packet'):
                                mask_msg = self.bridge.cv2_to_compressed_imgmsg(
                                    mask_img, dst_format=compressed_msg_codec)
                            else:
                                mask_msg = self.bridge.cv2_to_imgmsg(mask_img, encoding='mono8')
                            mask_msg.header.frame_id = image_frame_id
                            mask_msg.header.stamp = msg_timestamp
                        with self.profiler.measure('dbg_publish'):
                            self.segmentation_mask_image_pub.publish(mask_msg)

                    # show_image is a consumer too, so the colour mask must be BUILT
                    # for the local window even with nothing subscribed -- the same
                    # rule the base class applies to the 'detection' and 'mask'
                    # windows. Only the encode and publish go behind the subscriber
                    # test; putting the imshow there as well silently killed this one
                    # window while the other two kept working.
                    cmask_subscribed = (
                        publish_ok and self.segmentation_image_topic
                        and self.segmentation_image_pub.get_subscription_count() > 0)
                    if mask_img is not None and (self.show_image or cmask_subscribed):
                        with self.profiler.measure('dbg_encode'):
                            cv_image_inv = cv_image
                            if inverse_conversion is not None:
                                cv_image_inv = cv2.cvtColor(cv_image, inverse_conversion)
                            color_mask = cv2.bitwise_and(cv_image_inv, cv_image_inv, mask=mask_img)
                        if self.show_image:
                            try:
                                cv2.imshow('color_mask_image', color_mask)
                                cv2.waitKey(1)
                            except Exception as e:
                                self.get_logger().warning(
                                    f"Could not display window 'color_mask_image' (likely headless environment): {e}. Disabling show_image."
                                )
                                self.show_image = False

                    if mask_img is not None and cmask_subscribed:
                        with self.profiler.measure('dbg_encode'):
                            if self.image_message_format in ('compressed', 'packet'):
                                cmask_msg = self.bridge.cv2_to_compressed_imgmsg(
                                    color_mask, dst_format=compressed_msg_codec)
                            else:
                                cmask_msg = self.bridge.cv2_to_imgmsg(color_mask, encoding=msg_fmt)
                            cmask_msg.header.frame_id = image_frame_id
                            cmask_msg.header.stamp = msg_timestamp
                        with self.profiler.measure('dbg_publish'):
                            self.segmentation_image_pub.publish(cmask_msg)

                self._flush_frame(frame_t0)

            except Exception as e:
                # Flush anyway: a frame that failed still consumed time, and dropping
                # it from the window makes the profile look better than the node is.
                self._flush_frame(frame_t0)
                self.get_logger().error(f'Error processing image: {e}')

    # ------------------------------------------------------------- profiling

    def _record_e2e_age(self, msg_timestamp):
        """Record the age of the data we just published, in ms.

        `now - msg.header.stamp` is what the controller actually consumes: capture,
        transport, queue wait and every processing stage combined. Guarded because
        a bag replayed without use_sim_time can produce a nonsense stamp.
        """
        if not self.profiler.enabled:
            return
        try:
            stamp_ns = msg_timestamp.sec * 1_000_000_000 + msg_timestamp.nanosec
            age_ms = (self.get_clock().now().nanoseconds - stamp_ns) * 1e-6
        except (AttributeError, TypeError):
            return
        if 0.0 <= age_ms < 60_000.0:
            self.profiler.record('e2e_age', age_ms)

    def _flush_frame(self, frame_t0):
        """Record the whole-iteration wall time, then commit the frame.

        frame_total is the denominator for the share column and the residual check:
        frame_total minus the instrumented stages is time nothing accounted for.
        """
        self.profiler.record('frame_total', (time.perf_counter() - frame_t0) * 1000.0)
        self.profiler.flush(self)

    def camera_info_callback(self, msg):
        if self.camera_info is None or not self.static_camera_info:
            self.camera_info = msg

    # --------------------------------------------------------------- parsing

    def parse_results(self, results, header):
        # Image-only node: detections stay in pixel space and are published as
        # vision_msgs/Detection2DArray. Metric ObjectArray/ObstacleArray output
        # requires a depth or pointcloud projection and lives in yolo_detection_node.
        if results is None:
            return None, None, None
        if not results:
            return Detection2DArray(), None, None
        return self.create_detections_array(results[0], header)

    # ------------------------------------------------------- parameter callback

    def parameter_change_callback(self, params):
        """Handle common params via super, then handle single_stream-specific params."""
        result = super().parameter_change_callback(params)
        for param in params:
            name, val, ptype = param.name, param.value, param.type_
            if apply_profiler_param(self.profiler, name, val):
                pass
            elif name == 'model_path' and ptype == Parameter.Type.STRING:
                self.model_path = val
                # todo: reload model
            self.get_logger().info(f'Param {param.name} → {param.value}: success={result.successful}')
        return result


def main(args=None):
    rclpy.init(args=args)
    node = SingleStreamDetector()
    try:
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        node.get_logger().info('Shutting down...')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()