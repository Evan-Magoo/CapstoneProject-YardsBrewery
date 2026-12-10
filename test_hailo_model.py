#!/usr/bin/env python3
"""Test the HEF independently of the inspection station and GPIO."""
import argparse
from pathlib import Path
import hashlib

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="Saved model-input PNG files")
    parser.add_argument("--hef", type=Path, default=Path("can_grading_model.hef"))
    parser.add_argument("--float-input", action="store_true",
                        help="Compare float32 0-255 pixels with normal UINT8 input")
    args = parser.parse_args()

    import cv2
    import numpy as np
    from hailo_platform import (HEF, VDevice, HailoStreamInterface,
        ConfigureParams, InputVStreamParams, OutputVStreamParams,
        InferVStreams, FormatType)

    print("HEF:", args.hef.resolve())
    print("SHA256:", hashlib.sha256(args.hef.read_bytes()).hexdigest())
    hef = HEF(str(args.hef))
    inputs, outputs = hef.get_input_vstream_infos(), hef.get_output_vstream_infos()
    if len(inputs) != 1 or len(outputs) != 1:
        raise RuntimeError("Expected a single input and output")
    inp, out = inputs[0], outputs[0]
    print("Input:", inp.name, inp.shape, "format:", inp.format)
    print("Output:", out.name, out.shape, "format:", out.format)
    for label, info in (("Input", inp), ("Output", out)):
        q = getattr(info, "quant_info", None)
        if q is not None:
            print(label, "quantization:", "scale=", getattr(q, "qp_scale", None),
                  "zero_point=", getattr(q, "qp_zp", None))
    h, w, c = map(int, inp.shape)
    if c != 3 or int(np.prod(out.shape)) != 3:
        raise RuntimeError("Expected RGB input and three class scores")
    names = ("bad_can", "good_can", "no_can")
    with VDevice() as device:
        config = ConfigureParams.create_from_hef(hef, interface=HailoStreamInterface.PCIe)
        group = device.configure(hef, config)[0]
        dtype = FormatType.FLOAT32 if args.float_input else FormatType.UINT8
        input_params = InputVStreamParams.make_from_network_group(
            group, quantized=False, format_type=dtype)
        output_params = OutputVStreamParams.make_from_network_group(
            group, quantized=False, format_type=FormatType.FLOAT32)
        with group.activate():
            with InferVStreams(group, input_params, output_params) as pipeline:
                for path in args.images:
                    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                    if image is None:
                        print("Cannot read:", path)
                        continue
                    if image.shape[:2] != (h, w):
                        print(f"{path}: resizing {image.shape[:2]} to {(h,w)}")
                        image = cv2.resize(image, (w,h), interpolation=cv2.INTER_AREA)
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                    image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                    tensor = np.ascontiguousarray(image[None], dtype=np.float32 if args.float_input else np.uint8)
                    raw = pipeline.infer({inp.name: tensor})[out.name]
                    scores = np.asarray(raw).reshape(-1)
                    print(f"\n{path}")
                    print("Raw output:", scores.tolist(), "sum:", float(scores.sum()))
                    print("Scores:", ", ".join(f"{name}={score*100:.2f}%" for name,score in zip(names,scores)))
                    print("Highest score:", names[int(np.argmax(scores))])

if __name__ == "__main__":
    main()
