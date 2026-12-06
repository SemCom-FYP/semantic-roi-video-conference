"""The codecs the sender and receiver can run, behind one small interface.

    roi    semantic ROI layer on DCVC-UF LD (the system)
    plain  DCVC-UF LD without the ROI layer
    av1    libaom realtime through PyAV: the conventional baseline on the same transport

Sender:   analyse(frame) -> roi map or None        (may run on its own thread)
          encode(frame, roi_map, qp, profile, intra) -> (EncodedFrame, map for the wire or None)
Receiver: decode(EncodedFrame, map from the wire or None) -> Frame
"""
from fractions import Fraction

import numpy as np

from codec.bitstream import INTER, INTRA, REFRESH, EncodedFrame
from codec.frames import Frame
from stream.roistate import MapReceiver, MapSender

NAMES = ('roi', 'plain', 'av1')


class NeuralSender:
    def __init__(self, width, height, roi=True, finetuned=None, person='selfie', face='yunet',
                 interval=2):
        self.width, self.height, self.roi = width, height, roi
        if roi:
            from codec.roi_dcvc import RoiDCVC
            from semantic.roi import SemanticROI
            self.codec = RoiDCVC(finetuned=finetuned)
            self.semantic = SemanticROI(person=person, face=face, interval=interval)
            self.maps = MapSender()
        else:
            from codec.dcvc import DCVCUFLD
            self.codec, self.semantic = DCVCUFLD(), None

    def warmup(self):
        self.codec.warmup(self.width, self.height)
        if self.semantic:
            from stream.sources import Synthetic
            self.semantic(Synthetic(self.width, self.height).read())
            self.semantic.reset()

    def analyse(self, frame):
        return self.semantic(frame) if self.semantic else None

    def encode(self, frame, roi_map, qp, profile, intra):
        if not self.roi:
            return self.codec.encode_frame(frame, qp=qp, intra=intra), None
        # the encoder may turn the request into intra by itself on the first frame
        intra = intra or not self.codec.has_reference
        wire, profile, used = self.maps(roi_map, profile, intra)
        enc = self.codec.encode_frame(frame, qp=qp, intra=intra, roi_map=used, profile=profile)
        return enc, wire


class NeuralReceiver:
    def __init__(self, width, height, roi=True, finetuned=None):
        self.width, self.height, self.roi = width, height, roi
        if roi:
            from codec.roi_dcvc import RoiDCVC
            self.codec, self.maps = RoiDCVC(finetuned=finetuned), MapReceiver()
        else:
            from codec.dcvc import DCVCUFLD
            self.codec = DCVCUFLD()

    @property
    def roi_map(self):
        return self.maps.map if self.roi else None

    def warmup(self):
        self.codec.warmup(self.width, self.height, decoder=True)

    def decode(self, enc, wire):
        if not self.roi:
            return self.codec.decode_frame(enc)
        profile, roi_map = self.maps(wire)
        return self.codec.decode_frame(enc, roi_map=roi_map, profile=profile)


class Av1Sender:
    roi = False
    semantic = None

    def __init__(self, width, height, fps=30, kbps=300, speed=8):
        import av
        self.av = av
        self.width, self.height = width, height
        context = av.CodecContext.create('libaom-av1', 'w')
        context.width, context.height, context.pix_fmt = width, height, 'yuv420p'
        context.time_base, context.framerate = Fraction(1, fps), Fraction(fps, 1)
        context.bit_rate = int(kbps * 1000)
        context.gop_size = 9999
        rate = str(int(kbps * 1000))
        context.options = {'usage': 'realtime', 'cpu-used': str(speed), 'lag-in-frames': '0',
                           'row-mt': '1', 'minrate': rate, 'maxrate': rate,
                           'bufsize': str(int(kbps * 600))}
        context.thread_count = 8
        self.context = context
        self.index = 0

    def warmup(self):
        pass

    def analyse(self, frame):
        return None

    def encode(self, frame, roi_map, qp, profile, intra):
        planes = np.frombuffer(frame.tobytes(), np.uint8).reshape(self.height * 3 // 2, self.width)
        picture = self.av.VideoFrame.from_ndarray(planes, format='yuv420p')
        picture.pts = self.index
        if intra and self.index:
            picture.pict_type = self.av.video.frame.PictureType.I
        packets = self.context.encode(picture)
        self.index += 1
        data = b''.join(bytes(p) for p in packets)
        if not data:
            raise RuntimeError('the AV1 encoder held a frame back')
        key = any(p.is_keyframe for p in packets)
        kind = (INTRA if self.index == 1 else REFRESH) if key else INTER
        return EncodedFrame(kind, 0, 1, False, self.width, self.height, data), None


class Av1Receiver:
    roi = False
    roi_map = None

    def __init__(self, width, height):
        import av
        self.av = av
        self.width, self.height = width, height
        self._new()

    def _new(self):
        self.context = self.av.CodecContext.create('libdav1d', 'r')
        self.context.options = {'max_frame_delay': '1'}

    def warmup(self):
        pass

    def decode(self, enc, wire):
        if enc.is_intra:
            self._new()
        pictures = self.context.decode(self.av.Packet(enc.data))
        if not pictures:
            raise RuntimeError('AV1 decoder returned no picture')
        data = pictures[-1].to_ndarray(format='yuv420p').tobytes()
        return Frame.from_buffer(data, enc.width, enc.height)


def make_sender(name, width, height, fps=30, kbps=None, **options):
    if name == 'av1':
        return Av1Sender(width, height, fps=fps, kbps=kbps or 300)
    return NeuralSender(width, height, roi=name == 'roi', **options)


def make_receiver(name, width, height, finetuned=None):
    if name == 'av1':
        return Av1Receiver(width, height)
    return NeuralReceiver(width, height, roi=name == 'roi', finetuned=finetuned)
