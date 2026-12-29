// Lossless in-memory ONNX protobuf FP16-to-FP32 upcaster for non-shader-f16 WebGPU GPUs.

const ONNX_FLOAT = 1;
const ONNX_FLOAT16 = 10;
const GRAPH_REWRITE_FIELDS = new Set([1, 5, 11, 12, 13]);
const textDecoder = new TextDecoder();

interface WireReader {
  buf: Uint8Array;
  pos: number;
  end: number;
}

function readVarint(reader: WireReader): number {
  let result = 0;
  let shift = 0;
  while (reader.pos < reader.end) {
    const byte = reader.buf[reader.pos] ?? 0;
    reader.pos += 1;
    result += (byte & 0x7f) * 2 ** shift;
    if ((byte & 0x80) === 0) return result;
    shift += 7;
  }
  return result;
}

function readFieldEnd(buf: Uint8Array, pos: number, wire: number): number {
  if (wire === 0) {
    let cursor = pos;
    while (cursor < buf.length && ((buf.at(cursor) ?? 0) & 0x80) !== 0) {
      cursor += 1;
    }
    return cursor + (cursor < buf.length ? 1 : 0);
  }
  if (wire === 1) return pos + 8;
  if (wire === 5) return pos + 4;
  throw new Error(`Unsupported protobuf wire type: ${String(wire)}`);
}

function readDelimitedEnd(reader: WireReader, wire: number): number {
  if (wire === 2) {
    const len = readVarint(reader);
    return reader.pos + len;
  }
  return readFieldEnd(reader.buf, reader.pos, wire);
}

// Growable byte writer for single-pass protobuf rewriting without quadratic concatenation
class ProtoWriter {
  private buf: Uint8Array;
  private len = 0;

  public constructor(initialCapacity = 64) {
    this.buf = new Uint8Array(Math.max(16, initialCapacity));
  }

  private ensure(extra: number): void {
    const needed = this.len + extra;
    if (needed <= this.buf.length) return;
    let nextCap = this.buf.length * 2;
    while (nextCap < needed) nextCap *= 2;
    const grown = new Uint8Array(nextCap);
    grown.set(this.buf.subarray(0, this.len));
    this.buf = grown;
  }

  public writeByte(value: number): void {
    this.ensure(1);
    this.buf.set([value & 0xff], this.len);
    this.len += 1;
  }

  public writeVarint(value: number): void {
    let v = value;
    while (v >= 0x80) {
      this.writeByte((v & 0x7f) | 0x80);
      v = Math.floor(v / 128);
    }
    this.writeByte(v);
  }

  public writeTag(field: number, wire: number): void {
    this.writeVarint(field * 8 + wire);
  }

  public writeBytes(bytes: Uint8Array): void {
    this.ensure(bytes.length);
    this.buf.set(bytes, this.len);
    this.len += bytes.length;
  }

  public writeLengthDelimited(field: number, payload: Uint8Array): void {
    this.writeTag(field, 2);
    this.writeVarint(payload.length);
    this.writeBytes(payload);
  }

  // Return a tight view over written bytes without allocating a copy
  public toUint8Array(): Uint8Array {
    return this.buf.subarray(0, this.len);
  }
}

function copyField(
  reader: WireReader,
  out: ProtoWriter,
  fieldStart: number,
  wire: number,
): void {
  const fieldEnd = readDelimitedEnd(reader, wire);
  out.writeBytes(reader.buf.subarray(fieldStart, fieldEnd));
  reader.pos = fieldEnd;
}

// Convert packed little-endian IEEE-754 float16 bytes to float32 bytes without unsafe buffer casts
function upcastRawFp16Bytes(raw: Uint8Array): Uint8Array {
  const count = raw.length >> 1;
  const viewIn = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
  const out = new Uint8Array(count * 4);
  const viewOut = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let i = 0; i < count; i += 1) {
    viewOut.setFloat32(i * 4, viewIn.getFloat16(i * 2, true), true);
  }
  return out;
}

// Convert ONNX int32_data half-precision bit patterns into raw float32 bytes
function upcastInt32Fp16Bits(bits: readonly number[]): Uint8Array {
  const scratch = new DataView(new ArrayBuffer(2));
  const out = new Uint8Array(bits.length * 4);
  const viewOut = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (const [idx, rawBit] of bits.entries()) {
    scratch.setUint16(0, rawBit & 0xff_ff, true);
    viewOut.setFloat32(idx * 4, scratch.getFloat16(0, true), true);
  }
  return out;
}

function readTensorDataType(
  src: Uint8Array,
  start: number,
  end: number,
): number {
  const probe: WireReader = { buf: src, pos: start, end };
  while (probe.pos < end) {
    const tag = readVarint(probe);
    const field = Math.floor(tag / 8);
    const wire = tag & 7;
    if (field === 2 && wire === 0) return readVarint(probe);
    probe.pos = readDelimitedEnd(probe, wire);
  }
  return 0;
}

// Rewrite one TensorProto field when upcasting FLOAT16 to FLOAT
function writeTensorField(
  src: Uint8Array,
  reader: WireReader,
  out: ProtoWriter,
  int32Bits: number[],
): void {
  const fieldStart = reader.pos;
  const tag = readVarint(reader);
  const field = Math.floor(tag / 8);
  const wire = tag & 7;
  if (field === 2 && wire === 0) {
    readVarint(reader);
    out.writeTag(2, 0);
    out.writeVarint(ONNX_FLOAT);
    return;
  }
  if (field === 9 && wire === 2) {
    const len = readVarint(reader);
    const raw = src.subarray(reader.pos, reader.pos + len);
    reader.pos += len;
    out.writeLengthDelimited(9, upcastRawFp16Bytes(raw));
    return;
  }
  if (field === 5 && (wire === 0 || wire === 2)) {
    if (wire === 0) {
      int32Bits.push(readVarint(reader));
      return;
    }
    const len = readVarint(reader);
    const packedEnd = reader.pos + len;
    while (reader.pos < packedEnd) int32Bits.push(readVarint(reader));
    return;
  }
  copyField(reader, out, fieldStart, wire);
}

// Rewrite TensorProto from FLOAT16 (10) to FLOAT (1), handling both raw_data and int32_data
function rewriteTensorProto(
  src: Uint8Array,
  start: number,
  end: number,
): Uint8Array {
  if (readTensorDataType(src, start, end) !== ONNX_FLOAT16) {
    return src.subarray(start, end);
  }
  const reader: WireReader = { buf: src, pos: start, end };
  const out = new ProtoWriter((end - start) * 2 + 16);
  const int32Bits: number[] = [];
  while (reader.pos < end) {
    writeTensorField(src, reader, out, int32Bits);
  }
  if (int32Bits.length > 0) {
    out.writeLengthDelimited(9, upcastInt32Fp16Bits(int32Bits));
  }
  return out.toUint8Array();
}

// Replace a single varint field value if it equals FLOAT16 (10)
function rewriteVarintTypeField(
  src: Uint8Array,
  start: number,
  end: number,
  targetField: number,
): Uint8Array {
  const reader: WireReader = { buf: src, pos: start, end };
  const out = new ProtoWriter(end - start);
  let changed = false;
  while (reader.pos < end) {
    const fieldStart = reader.pos;
    const tag = readVarint(reader);
    const field = Math.floor(tag / 8);
    const wire = tag & 7;
    if (field === targetField && wire === 0) {
      const value = readVarint(reader);
      if (value === ONNX_FLOAT16) {
        out.writeTag(targetField, 0);
        out.writeVarint(ONNX_FLOAT);
        changed = true;
      } else {
        out.writeBytes(src.subarray(fieldStart, reader.pos));
      }
      continue;
    }
    copyField(reader, out, fieldStart, wire);
  }
  return changed ? out.toUint8Array() : src.subarray(start, end);
}

// Rewrite one length-delimited child field when the nested rewriter returns a modified slice
function rewriteSubmessageField(
  reader: WireReader,
  targetField: number,
  rewriter: (buf: Uint8Array, s: number, e: number) => Uint8Array,
): Uint8Array {
  const { buf: src, pos: start, end } = reader;
  const cursor: WireReader = { buf: src, pos: start, end };
  const out = new ProtoWriter(end - start);
  let changed = false;
  while (cursor.pos < end) {
    const fieldStart = cursor.pos;
    const tag = readVarint(cursor);
    const field = Math.floor(tag / 8);
    const wire = tag & 7;
    if (field === targetField && wire === 2) {
      const len = readVarint(cursor);
      const payloadStart = cursor.pos;
      const payloadEnd = payloadStart + len;
      const rewritten = rewriter(src, payloadStart, payloadEnd);
      if (
        rewritten.buffer !== src.buffer ||
        rewritten.byteOffset !== payloadStart
      ) {
        changed = true;
      }
      out.writeLengthDelimited(targetField, rewritten);
      cursor.pos = payloadEnd;
      continue;
    }
    copyField(cursor, out, fieldStart, wire);
  }
  return changed ? out.toUint8Array() : src.subarray(start, end);
}

// Walk ValueInfoProto -> TypeProto -> TensorTypeProto to update elem_type from 10 to 1
function rewriteValueInfoProto(
  src: Uint8Array,
  start: number,
  end: number,
): Uint8Array {
  return rewriteSubmessageField(
    { buf: src, pos: start, end },
    2,
    (buf, ts, te) =>
      rewriteSubmessageField({ buf, pos: ts, end: te }, 1, (tBuf, es, ee) =>
        rewriteVarintTypeField(tBuf, es, ee, 1),
      ),
  );
}

function isCastToFp16Attr(
  src: Uint8Array,
  start: number,
  end: number,
): boolean {
  const probe: WireReader = { buf: src, pos: start, end };
  let isTo = false;
  let isFp16 = false;
  while (probe.pos < end) {
    const tag = readVarint(probe);
    const field = Math.floor(tag / 8);
    const wire = tag & 7;
    if (field === 1 && wire === 2) {
      const len = readVarint(probe);
      isTo =
        textDecoder.decode(src.subarray(probe.pos, probe.pos + len)) === "to";
      probe.pos += len;
    } else if (field === 3 && wire === 0) {
      isFp16 = readVarint(probe) === ONNX_FLOAT16;
    } else {
      probe.pos = readDelimitedEnd(probe, wire);
    }
  }
  return isTo && isFp16;
}

function rewriteCastToAttr(
  src: Uint8Array,
  start: number,
  end: number,
): Uint8Array {
  return isCastToFp16Attr(src, start, end)
    ? rewriteVarintTypeField(src, start, end, 3)
    : src.subarray(start, end);
}

// Rewrite Cast attribute "to" from FLOAT16 (10) to FLOAT (1) inside Cast nodes
function isCastNode(src: Uint8Array, start: number, end: number): boolean {
  const probe: WireReader = { buf: src, pos: start, end };
  while (probe.pos < end) {
    const tag = readVarint(probe);
    const field = Math.floor(tag / 8);
    const wire = tag & 7;
    if (field === 4 && wire === 2) {
      const len = readVarint(probe);
      return (
        textDecoder.decode(src.subarray(probe.pos, probe.pos + len)) === "Cast"
      );
    }
    probe.pos = readDelimitedEnd(probe, wire);
  }
  return false;
}

function rewriteNodeProto(
  src: Uint8Array,
  start: number,
  end: number,
): Uint8Array {
  return isCastNode(src, start, end)
    ? rewriteSubmessageField(
        { buf: src, pos: start, end },
        5,
        rewriteCastToAttr,
      )
    : src.subarray(start, end);
}

function rewriteGraphField(
  field: number,
  src: Uint8Array,
  start: number,
  end: number,
): Uint8Array {
  if (field === 5) return rewriteTensorProto(src, start, end);
  if (field === 1) return rewriteNodeProto(src, start, end);
  return rewriteValueInfoProto(src, start, end);
}

// Upcast every FP16 initializer, Cast(to=FP16), and value_info inside an ONNX GraphProto
function rewriteGraphProto(
  src: Uint8Array,
  start: number,
  end: number,
): Uint8Array {
  const reader: WireReader = { buf: src, pos: start, end };
  const out = new ProtoWriter((end - start) * 2 + 1024);
  while (reader.pos < end) {
    const fieldStart = reader.pos;
    const tag = readVarint(reader);
    const field = Math.floor(tag / 8);
    const wire = tag & 7;
    if (wire === 2 && GRAPH_REWRITE_FIELDS.has(field)) {
      const len = readVarint(reader);
      const subStart = reader.pos;
      const subEnd = subStart + len;
      out.writeLengthDelimited(
        field,
        rewriteGraphField(field, src, subStart, subEnd),
      );
      reader.pos = subEnd;
      continue;
    }
    copyField(reader, out, fieldStart, wire);
  }
  return out.toUint8Array();
}

// Convert an FP16-backbone ONNX model buffer to pure FP32 so non-shader-f16 WebGPU GPUs run natively
export function upcastOnnxFp16ToFp32(modelBytes: Uint8Array): Uint8Array {
  return rewriteSubmessageField(
    { buf: modelBytes, pos: 0, end: modelBytes.length },
    7,
    rewriteGraphProto,
  );
}
