"""Apply bounded detector batching and lazy keypoint-cache lookup to pinned Eagle."""

import argparse
from pathlib import Path


MARKER = "# video-to-spadl: bounded detector batching"


def optimize(root: Path):
    path = root / "eagle/models/coordinate_model.py"
    source = path.read_text(encoding="utf-8")
    if MARKER in source:
        return
    for index, frame in (("i", "frame"), ("j", "next_frame")):
        source = source.replace(f"mem.get({index}, self.detect_keypoints({frame}))",
                                f"(mem[{index}] if {index} in mem else self.detect_keypoints({frame}))")
    loop = '        for i, frame in tqdm(enumerate(frames), desc="Processing Frames", total=len(frames)) if verbose else enumerate(frames):'
    detection = "        detector_pred = self.detector_model(frame, verbose=False, conf=low_conf)"
    if source.count(loop) != 1 or source.count(detection) != 1:
        raise ValueError("Unexpected Eagle revision; the performance patch cannot be applied")
    source = source.replace(loop, f'''        {MARKER}
        self._vts_frames = frames
        self._vts_batch = {{}}
        self._vts_batch_size = 4
{loop}
            self._vts_index = i''')
    source = source.replace(detection, '''        # Maintain sequential tracker updates; cache only object detections.
        frame_index = getattr(self, "_vts_index", None)
        if frame_index is None:
            detector_pred = self.detector_model(frame, verbose=False, conf=low_conf)
        else:
            if frame_index not in self._vts_batch:
                count = min(self._vts_batch_size, len(self._vts_frames) - frame_index)
                while True:
                    try:
                        batch = self.detector_model(list(self._vts_frames[frame_index:frame_index + count]),
                                                    verbose=False, conf=low_conf)
                        self._vts_batch = {frame_index + offset: result.cpu()
                                           for offset, result in enumerate(batch)}
                        del batch
                        break
                    except torch.cuda.OutOfMemoryError:
                        if count == 1:
                            raise
                        count = max(1, count // 2)
                        self._vts_batch_size = count
                        torch.cuda.empty_cache()
                        print(f"Eagle detector batch reduced to {count} after CUDA memory pressure", flush=True)
            detector_pred = [self._vts_batch.pop(frame_index)]''')
    # Avoid retaining all decoded video frames after processing a clip.
    source = source.replace("        return res\n\n    def calculate_optical_flow", "        self._vts_frames = None\n        self._vts_index = None\n        self._vts_batch = {}\n        return res\n\n    def calculate_optical_flow", 1)
    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf-8")
    print("Eagle optimized: lazy pitch-keypoint cache, four-frame detector batches with CUDA OOM fallback.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    optimize(parser.parse_args().root)
