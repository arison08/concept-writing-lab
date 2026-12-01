"""Device placement for phase measurements. Stimulus construction stays on CPU."""

import torch

from visual_runner.measure import Detector, BACKGROUND, PERSON


class CudaDetector(Detector):
    def __init__(self, threads):
        super().__init__(threads)
        self.device = torch.device("cuda")
        self.model.to(self.device)
        self.fg = self.fg.to(self.device)
        self.route_w = self.route_w.to(self.device)
        for name in ("Wf", "bf", "s_h", "dw_w", "dw_b", "W_out", "b_out"):
            setattr(self.circ, name, getattr(self.circ, name).to(self.device))

    def projection_inputs(self, images):
        # Use the same CPU normalization and resize before transferring the batch.
        il, _ = self.model.transform(images)
        return self.circ.block[:-1](il.tensors.to(self.device))

    def phase_readouts(self, out, cell, anchors, classes, upstream, channel):
        r, c = cell
        ys, xs = self.window(cell)
        columns = []
        for ch in upstream:
            columns.extend((out["x"][:, ch, ys, xs].mean((-2, -1)), out["x"][:, ch, r, c]))
        gate = out["gate"][:, r, c]
        post = gate.clamp(0, 6)
        columns.extend((gate, post, *(post[:, None] * self.route_w).unbind(1)))
        for level, anchor_type in anchors:
            idx, _ = self.anchor_index(level, cell, anchor_type)
            logits = out["cls"][:, idx]
            cls = classes[f"L{level}t{anchor_type}"]
            columns.extend((*out["reg"][:, idx].unbind(1), logits[:, PERSON] - logits[:, BACKGROUND],
                            logits[:, cls] - logits[:, BACKGROUND]))
        feat = out["feat0"][:, channel]
        columns.extend((out["z"][:, channel, r, c], feat[:, r, c], feat[:, ys, xs].mean((-2, -1))))
        return torch.stack(columns, dim=1).cpu().numpy()


def backend(device):
    if device == "cpu":
        return {"device": "cpu"}
    if not torch.cuda.is_available():
        raise SystemExit("CUDA requested, but PyTorch cannot access a CUDA GPU")
    return {"device": device, "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "tf32": False, "deterministic_convolution": True}


def make_detector(threads, device):
    if device == "cpu":
        return Detector(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return CudaDetector(threads)
