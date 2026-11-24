"""Offline LeRobot encoding must apply backpressure instead of dropping frames."""
import queue
import time
from types import MethodType

def feed_frame(self, video_key, image):
    if not self._episode_active:
        raise RuntimeError('No active video episode')
    frame=image.copy()
    deadline=time.monotonic()+60
    while True:
        thread=self._threads[video_key]
        if not thread.is_alive():
            raise RuntimeError(f'Encoder for {video_key} stopped before receiving all frames')
        try:
            self._frame_queues[video_key].put(frame,timeout=0.25)
            return
        except queue.Full:
            if time.monotonic()>=deadline:
                raise TimeoutError(f'Encoder for {video_key} stalled for 60 s; aborting instead of dropping a frame')

def install_lossless_feed(dataset):
    encoder=dataset._streaming_encoder
    assert encoder is not None
    for name in ('_episode_active','_frame_queues','_threads'):
        if not hasattr(encoder,name):raise RuntimeError(f'Unsupported streaming encoder: missing {name}')
    encoder.feed_frame=MethodType(feed_frame,encoder)
