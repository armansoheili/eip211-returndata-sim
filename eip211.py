"""EIP-211 return-data opcodes simulator in pure Python.

EIP-211 (Byzantium) added two opcodes for reading the data returned by the
most recent CALL-like operation in the current frame:

* ``RETURNDATASIZE`` (0x3d, 2 gas) -- pushes the size of the return-data
  buffer.
* ``RETURNDATACOPY`` (0x3e, 3 gas + 3 per 32-byte word copied + memory
  expansion) -- copies a slice of the buffer into memory.  It pops
  ``destOffset`` (top of stack), ``offset`` and ``size``.  Reading past the
  end of the buffer (``offset + size > len``) is an exceptional halt, not a
  zero-fill -- that check is what makes the buffer safe to probe.

Before EIP-211 a caller had to guess the return size in advance and have
the CALL write straight into a fixed memory region, so variable-length
returns (and revert reasons) were effectively unreadable.  The buffer is
per-frame: every CALL / CREATE-family operation replaces it, whether the
callee returned normally or reverted (a revert's data lands in the buffer
too, which is how ``Error(string)`` / ``Panic(uint256)`` reasons surface).

Run the doctests with:  python3 eip211.py
"""

# --- Opcode / fork constants -------------------------------------------------

RETURNDATASIZE = 0x3D
RETURNDATACOPY = 0x3E

RETURNDATASIZE_GAS = 2
RETURNDATACOPY_BASE_GAS = 3
COPY_WORD_GAS = 3  # per 32-byte word, same as CALLDATACOPY / CODECOPY

# Fork order for gating; EIP-211 activated in Byzantium.
FORKS = ["homestead", "tangerine-whistle", "spurious-dragon", "byzantium",
         "constantinople", "istanbul", "berlin", "london", "shanghai",
         "cancun"]
BYZANTIUM_INDEX = FORKS.index("byzantium")

ERROR_SELECTOR = bytes.fromhex("08c379a0")   # Error(string)
PANIC_SELECTOR = bytes.fromhex("4e487b71")   # Panic(uint256)

PANIC_CODES = {
    0x00: "generic compiler panic",
    0x01: "assert(false)",
    0x11: "arithmetic overflow/underflow",
    0x12: "division or modulo by zero",
    0x21: "invalid enum conversion",
    0x22: "corrupted storage byte array",
    0x31: "pop on empty array",
    0x32: "array index out of bounds",
    0x41: "memory allocation overflow",
    0x51: "call to invalid internal function",
}


class InvalidOpcode(Exception):
    """Opcode not available in the active fork (pre-Byzantium here)."""


class ReturnDataOutOfBounds(Exception):
    """RETURNDATACOPY tried to read past the end of the buffer."""


class OutOfGas(Exception):
    """The frame ran out of gas."""


def fork_has_returndata(fork):
    """True if `fork` includes EIP-211 (Byzantium or later).

    >>> fork_has_returndata("spurious-dragon")
    False
    >>> fork_has_returndata("byzantium")
    True
    >>> fork_has_returndata("cancun")
    True
    """
    return FORKS.index(fork) >= BYZANTIUM_INDEX


# --- Gas math ----------------------------------------------------------------

def words_for(size):
    """32-byte words needed for `size` bytes, rounding up.

    >>> words_for(0), words_for(1), words_for(32), words_for(33)
    (0, 1, 1, 2)
    """
    return (size + 31) // 32


def memory_cost(words):
    """Standard EVM memory cost for `words` words: 3*w + w**2 // 512.

    >>> memory_cost(0), memory_cost(1), memory_cost(32), memory_cost(512)
    (0, 3, 98, 2048)
    """
    return 3 * words + words * words // 512


def memory_expansion_cost(current_words, dest_offset, size):
    """Extra gas to grow memory so [dest_offset, dest_offset+size) fits.

    A zero-size copy touches no memory, so it never expands it.

    >>> memory_expansion_cost(0, 0, 0)
    0
    >>> memory_expansion_cost(0, 0, 32)
    3
    >>> memory_expansion_cost(1, 0, 32)   # already fits
    0
    >>> memory_expansion_cost(0, 32, 32)  # grows to 2 words: 3*2 = 6
    6
    """
    if size == 0:
        return 0
    needed = words_for(dest_offset + size)
    if needed <= current_words:
        return 0
    return memory_cost(needed) - memory_cost(current_words)


def returndatacopy_gas(size, dest_offset=0, current_mem_words=0):
    """Total RETURNDATACOPY gas: base + per-word + memory expansion.

    >>> returndatacopy_gas(0)
    3
    >>> returndatacopy_gas(32)
    9
    >>> returndatacopy_gas(33)          # 3 + 2*3 + expansion to 2 words (6)
    15
    >>> returndatacopy_gas(32, dest_offset=0, current_mem_words=1)
    6
    """
    return (RETURNDATACOPY_BASE_GAS
            + COPY_WORD_GAS * words_for(size)
            + memory_expansion_cost(current_mem_words, dest_offset, size))


# --- The per-frame buffer ----------------------------------------------------

class Frame:
    """One call frame with its own return-data buffer and memory.

    The buffer starts empty, and every call replaces it wholesale -- it is
    never appended to, and an inner frame's buffer does not leak into its
    caller until the inner frame returns/reverts into it.

    >>> f = Frame()
    >>> f.returndatasize()
    0
    >>> f.record_call(bytes.fromhex("deadbeef"), success=True)
    >>> f.returndatasize()
    4
    >>> f.returndatacopy(0, 0, 4)
    9
    >>> bytes(f.memory[:4]).hex()
    'deadbeef'
    >>> f.record_call(b"", success=True)   # replaced, not appended
    >>> f.returndatasize()
    0
    """

    def __init__(self, fork="cancun"):
        self.fork = fork
        self.buffer = b""
        self.memory = bytearray()

    def _require_eip211(self, opcode):
        if not fork_has_returndata(self.fork):
            raise InvalidOpcode(
                f"opcode 0x{opcode:02x} not available before Byzantium")

    def record_call(self, data, success=True):
        """Store a finished CALL/CREATE's output in the buffer.

        `success=False` means the callee reverted; its revert data still
        lands in the buffer, which is the whole point for error reasons.

        >>> f = Frame()
        >>> f.record_call(encode_error("nope"), success=False)
        >>> f.returndatasize()
        100
        >>> decode_revert(f.buffer)
        ('Error', 'nope')
        """
        self.buffer = bytes(data)

    def returndatasize(self):
        """RETURNDATASIZE: length of the current buffer.

        >>> Frame(fork="spurious-dragon").returndatasize()
        Traceback (most recent call last):
        ...
        InvalidOpcode: opcode 0x3d not available before Byzantium
        """
        self._require_eip211(RETURNDATASIZE)
        return len(self.buffer)

    def read(self, offset, size):
        """The slice RETURNDATACOPY would copy, with the bounds check.

        >>> f = Frame(); f.record_call(b"hello")
        >>> f.read(1, 3)
        b'ell'
        >>> f.read(5, 0)
        b''
        >>> f.read(4, 2)
        Traceback (most recent call last):
        ...
        ReturnDataOutOfBounds: offset 4 + size 2 exceeds return data length 5
        >>> f.read(6, 0)   # even a zero-size copy may not start past the end
        Traceback (most recent call last):
        ...
        ReturnDataOutOfBounds: offset 6 + size 0 exceeds return data length 5
        """
        if offset < 0 or size < 0 or offset + size > len(self.buffer):
            raise ReturnDataOutOfBounds(
                f"offset {offset} + size {size} exceeds return data "
                f"length {len(self.buffer)}")
        return self.buffer[offset:offset + size]

    def returndatacopy(self, dest_offset, offset, size):
        """RETURNDATACOPY into memory; returns the gas charged.

        Memory is zero-extended up to the end of the copied region.

        >>> f = Frame(); f.record_call(b"hello world")
        >>> f.returndatacopy(32, 6, 5)     # 3 + 3 (1 word) + 6 (2-word mem)
        12
        >>> bytes(f.memory[32:37])
        b'world'
        >>> len(f.memory)
        64
        >>> Frame(fork="homestead").returndatacopy(0, 0, 0)
        Traceback (most recent call last):
        ...
        InvalidOpcode: opcode 0x3e not available before Byzantium
        """
        self._require_eip211(RETURNDATACOPY)
        chunk = self.read(offset, size)
        gas = returndatacopy_gas(size, dest_offset,
                                 words_for(len(self.memory)))
        end = dest_offset + size
        if end > len(self.memory):
            # Memory grows in whole words.
            self.memory.extend(b"\x00" * (words_for(end) * 32
                                          - len(self.memory)))
        self.memory[dest_offset:end] = chunk
        return gas


# --- Revert-reason helpers ---------------------------------------------------

def encode_error(message):
    """ABI-encode an ``Error(string)`` revert payload.

    >>> len(encode_error("nope"))   # 4 selector + 32 offset + 32 len + 32 data
    100
    >>> encode_error("")[:4].hex()
    '08c379a0'
    """
    raw = message.encode()
    padded = raw + b"\x00" * (-len(raw) % 32)
    return (ERROR_SELECTOR + (32).to_bytes(32, "big")
            + len(raw).to_bytes(32, "big") + padded)


def encode_panic(code):
    """ABI-encode a ``Panic(uint256)`` revert payload.

    >>> encode_panic(0x11).hex()
    '4e487b710000000000000000000000000000000000000000000000000000000000000011'
    """
    return PANIC_SELECTOR + code.to_bytes(32, "big")


def decode_revert(data):
    """Decode a revert payload from the buffer, or None if unrecognised.

    >>> decode_revert(encode_error("insufficient balance"))
    ('Error', 'insufficient balance')
    >>> decode_revert(encode_panic(0x12))
    ('Panic', 18, 'division or modulo by zero')
    >>> decode_revert(b"\\xde\\xad") is None
    True
    >>> decode_revert(b"") is None
    True
    """
    if len(data) >= 4 and data[:4] == ERROR_SELECTOR and len(data) >= 68:
        offset = int.from_bytes(data[4:36], "big")
        start = 4 + offset
        if start + 32 <= len(data):
            length = int.from_bytes(data[start:start + 32], "big")
            raw = data[start + 32:start + 32 + length]
            return ("Error", raw.decode(errors="replace"))
        return None
    if len(data) >= 36 and data[:4] == PANIC_SELECTOR:
        code = int.from_bytes(data[4:36], "big")
        return ("Panic", code, PANIC_CODES.get(code, "unknown panic code"))
    return None


# --- Tiny stack machine ------------------------------------------------------
# Supports PUSH1/PUSH2, POP, ADD, RETURNDATASIZE, RETURNDATACOPY, RETURN,
# STOP -- enough to show the copy pattern a compiler emits: probe the size,
# then copy exactly that many bytes.

PUSH1, PUSH2, POP, ADD, RETURN, STOP = 0x60, 0x61, 0x50, 0x01, 0xF3, 0x00
_SIMPLE_GAS = {PUSH1: 3, PUSH2: 3, POP: 2, ADD: 3, RETURN: 0, STOP: 0}


def run(code, frame, gas=100_000):
    """Execute `code` against `frame`; return (gas_used, returned_bytes).

    RETURNDATACOPY pops destOffset, then offset, then size, so the push
    order in bytecode is size, offset, destOffset.

    Copy the whole buffer to memory[0:] and return it (buffer b"hi"):

    >>> f = Frame(); f.record_call(b"hi")
    >>> prog = bytes([RETURNDATASIZE, PUSH1, 0, PUSH1, 0, RETURNDATACOPY,
    ...               RETURNDATASIZE, PUSH1, 0, RETURN])
    >>> used, out = run(prog, f)
    >>> out
    b'hi'
    >>> used   # 2 + 3 + 3 + 9 (copy incl. expansion) + 2 + 3 + 0
    22

    Pre-Byzantium the very first opcode is invalid:

    >>> run(bytes([RETURNDATASIZE, STOP]), Frame(fork="spurious-dragon"))
    Traceback (most recent call last):
    ...
    InvalidOpcode: opcode 0x3d not available before Byzantium

    Copying past the end halts exceptionally:

    >>> f = Frame(); f.record_call(b"hi")
    >>> run(bytes([PUSH1, 3, PUSH1, 0, PUSH1, 0, RETURNDATACOPY, STOP]), f)
    Traceback (most recent call last):
    ...
    ReturnDataOutOfBounds: offset 0 + size 3 exceeds return data length 2
    """
    stack = []
    pc = 0
    used = 0

    def charge(amount):
        nonlocal used
        used += amount
        if used > gas:
            raise OutOfGas(f"used {used} > budget {gas}")

    while pc < len(code):
        op = code[pc]
        pc += 1
        if op == STOP:
            charge(0)
            return used, b""
        if op in (PUSH1, PUSH2):
            charge(_SIMPLE_GAS[op])
            n = op - PUSH1 + 1
            stack.append(int.from_bytes(code[pc:pc + n].ljust(n, b"\x00"),
                                        "big"))
            pc += n
        elif op == POP:
            charge(_SIMPLE_GAS[op])
            stack.pop()
        elif op == ADD:
            charge(_SIMPLE_GAS[op])
            stack.append((stack.pop() + stack.pop()) % (1 << 256))
        elif op == RETURNDATASIZE:
            charge(RETURNDATASIZE_GAS)
            stack.append(frame.returndatasize())
        elif op == RETURNDATACOPY:
            dest_offset, offset, size = stack.pop(), stack.pop(), stack.pop()
            charge(frame.returndatacopy(dest_offset, offset, size))
        elif op == RETURN:
            charge(0)
            offset, size = stack.pop(), stack.pop()
            return used, bytes(frame.memory[offset:offset + size])
        else:
            raise InvalidOpcode(f"unsupported opcode 0x{op:02x}")
    return used, b""


if __name__ == "__main__":
    import doctest
    results = doctest.testmod()
    print(f"{results.attempted - results.failed}/{results.attempted} "
          f"doctests passed")

    # Demo: a callee reverts with a reason; the caller reads it back.
    frame = Frame()
    frame.record_call(encode_error("insufficient balance"), success=False)
    print("returndatasize:", frame.returndatasize())
    gas = frame.returndatacopy(0, 0, frame.returndatasize())
    print("copy gas:", gas)
    print("decoded:", decode_revert(bytes(frame.memory[:frame.returndatasize()])))
