"""Receive live Unicorn LSL samples and print the latest sample in each batch."""

from argparse import ArgumentParser
from math import inf, isfinite
from time import monotonic

from pylsl import StreamInlet, resolve_byprop


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stream", default="Unicorn", help="Unicorn LSL Streamname")
    parser.add_argument("--seconds", type=float, help="Duration of the sample check")
    args = parser.parse_args()

    if args.seconds is not None and (not isfinite(args.seconds) or args.seconds <= 0):
        parser.error("--seconds must be a positive, finite number")

    streams = resolve_byprop("name", args.stream, timeout=6.0)
    if not streams:
        raise SystemExit(f"Stream {args.stream!r} was not found. Check Streamname and Start in Unicorn LSL.")

    stream = streams[0]
    inlet = StreamInlet(stream)
    sample_count = 0

    try:
        inlet.open_stream(timeout=5.0)
        print(f"{stream.name()} | nominal {stream.nominal_srate():g} Hz | {stream.channel_count()} channels", flush=True)
        stop_at = inf if args.seconds is None else monotonic() + args.seconds

        while True:
            remaining = stop_at - monotonic()
            if remaining <= 0:
                break

            # Each row in samples is one sample across all channels.
            samples, timestamps = inlet.pull_chunk(timeout=min(1.0, remaining), max_samples=250)
            if not samples:
                continue

            sample_count += len(samples)
            latest = ", ".join(f"{value:.3f}" for value in samples[-1])
            print(f"t={timestamps[-1]:.3f} s | batch={len(samples)} | [{latest}]", flush=True)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        raise SystemExit(f"LSL connection error for {args.stream!r}: {error}") from error
    finally:
        inlet.close_stream()

    if sample_count == 0:
        raise SystemExit("The stream was found but no samples were received.")
    print(f"Received {sample_count} samples.")


if __name__ == "__main__":
    main()
