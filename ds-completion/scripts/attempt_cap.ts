// A pi extension for scripts/attempt.sh with CAP=N: a tool result's text longer than N bytes is
// cut to its first N, with a line that says so and how much there was. pi's own limit is 50 KB
// or 2,000 lines a result; at the served model's prompt speed 10 KB is half a minute, and it
// reads files whole (step 344). The limit: the environment's ATTEMPT_CAP, in bytes.
export default function (pi: any) {
  const cap = parseInt(process.env.ATTEMPT_CAP || "0", 10);
  if (!(cap > 0)) return;
  pi.on("tool_result", async (event: any) => {
    let left = cap, total = 0, cut = false;
    const content = (event.content || []).map((c: any) => {
      if (c.type !== "text") return c;
      const bytes = Buffer.from(c.text, "utf8");
      total += bytes.length;
      if (bytes.length <= left) { left -= bytes.length; return c; }
      cut = true;
      // (not inside a character: the bytes 10xxxxxx continue one)
      let n = left;
      while (n > 0 && (bytes[n] & 0xc0) === 0x80) n--;
      left = 0;
      return { ...c, text: bytes.subarray(0, n).toString("utf8") };
    });
    if (!cut) return;
    content.push({ type: "text", text: `\n[the output was cut: the first ${cap} of its ${total} bytes are above. Ask for less: a search, or a smaller range of lines.]` });
    return { content };
  });
}
