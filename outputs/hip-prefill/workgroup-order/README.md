# Workgroup order for long prompt attention

This experiment changes which query group, KV head and KV partition a workgroup owns. Mode 1 visits all query groups for one KV head consecutively. Modes 2–4 interleave partitions in stripes of two, four and eight. Mode 5 makes the partition index advance fastest. Every workgroup still accumulates the same ordered keys and writes the same output partition.

All five alternatives matched every output byte across eight fixtures. On the 123,136-key causal case the original order took 17.23 ms. The alternatives took 17.81, 17.86, 17.87, 17.67 and 19.15 ms. At 63,232 keys the best alternative took 17.42 ms versus 17.70 ms for the control. The serving build retains the original order. [Timings and hashes](operator-runs.json.gz) · [Per-shape medians](operator-summary.json)

Apply [the order patch](order.patch) after the [selected attention patch](../../long-context-attention/attention.patch). Use the [operator build](../../decode-attention/softmax/build.sh) with `workgroup-order` and the [prefill screen](../value-layout/screen.py) with `--explicit-causal`.
