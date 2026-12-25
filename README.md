# eip211-returndata-sim

A pure-Python simulator of [EIP-211](https://eips.ethereum.org/EIPS/eip-211),
the Byzantium opcodes for reading a sub-call's return data:

- `RETURNDATASIZE` (`0x3d`, 2 gas) — size of the current frame's
  return-data buffer.
- `RETURNDATACOPY` (`0x3e`, 3 gas + 3 per 32-byte word + memory
  expansion) — copy a slice of the buffer into memory. Reading past the
  end (`offset + size > len`) is an exceptional halt, never a zero-fill.

Before EIP-211, a caller had to fix the return region's size in advance,
so variable-length returns and revert reasons were effectively unreadable.
The buffer is per-frame and is replaced by every CALL/CREATE-family
operation — including reverts, which is how `Error(string)` and
`Panic(uint256)` reasons reach the caller.

## What's inside (`eip211.py`)

- `Frame` — per-frame buffer + memory, with `record_call`,
  `returndatasize`, `read` (bounds-checked slice) and `returndatacopy`
  (returns gas charged, grows memory in whole words).
- Gas math: `returndatacopy_gas`, `memory_cost`,
  `memory_expansion_cost`, `words_for`.
- Fork gating: both opcodes raise `InvalidOpcode` before Byzantium.
- Revert helpers: `encode_error` / `encode_panic` / `decode_revert`
  (with the standard Solidity panic-code table).
- A tiny stack machine (`run`) supporting `PUSH1/PUSH2`, `POP`, `ADD`,
  `RETURNDATASIZE`, `RETURNDATACOPY`, `RETURN`, `STOP` — enough to show
  the probe-then-copy pattern compilers emit.

## Run

```bash
python3 eip211.py   # doctests + a revert-reason demo
```

No dependencies; Python 3.8+.
