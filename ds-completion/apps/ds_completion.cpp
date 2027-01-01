// ds-completion: DeepSeek-V4.1-Flash text completion.
//
//   ds-completion -m <model-00001-of-000NN.gguf> --rt <dense-fp8.gguf> (-p "prompt" | -f prompt.txt | -i | --requests)
//                 [--chat | --think [--effort 75]] [-n 128] [-t 16] [--max-ctx 65536] [--record run.json [--record-label k=v,...]]
//                 [--gpu D] [--placement file [--moe-dies 0,1,2,3] [--split-head] [--cache-loads R [--cache-period N] [--cache-window N] [--cache-min N] [--cache-wait]]] [--profile]
//
// The prompt first, then the reply: the prompt in chunks of --prefill-chunk, then one token per
// step or, with --dspark --spec, several (the same output). Greedy unless --temp is given. --chat wraps the
// prompt as one user turn in the model's chat format without thinking, --think with it (the
// strings encoding/encoding.py produces; --effort is its reasoning effort, 1-100, default 75);
// otherwise the prompt is raw text after BOS. -f reads the prompt from a file.
// Only the tokenizer comes from libllama (vocab-only load).
// --requests (ds-completion, in place of a prompt): prompts from stdin, each going on from the
// context the last one left or from a saved point where it can, else on an empty context; the
// replies' tokens as lines on stdout (docs/requests.md; README steps 152, 158, 160).
// More options (sampling, speculation, traces): docs/running.md, "Options".
// --record FILE: the run as one JSON object (docs/record.md): a few of its arguments, the prompt's
// token count and hash, the GPU clock setting, the bytes read from storage per phase, the
// speculative loop's totals, the routed experts' uses, placement and cache totals, and the times
// the "# ..." lines on stderr report.
// Built with make HIP=1. --rt <dense-fp8.gguf> is required: every token goes through the own
// runtime (src/rt.h: the dense part on GPU D in exact fp8, routed experts on the CPU or, with
// --placement, partly on GPUs). (Until README step 193 this file also built ds-ref, the model on
// the CPU alone as ggml graphs: the first implementation, removed in steps 192-194.)

#include "clock.h"
#include "env.h"
#include "fatal.h"
#include "llama.h"
#include "prompt_tokens.h"
#include "record.h"
#include "row_hash.h"
#include "sampler.h"

#include <sstream>
#include "think_view.h"
#include "token_record.h"

#include "rt.h"

#include <algorithm>
#include <csignal>
#include <execinfo.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>

// special: the text of a special token too (false: it prints as nothing)
static std::string piece(const llama_vocab* v, int32_t tok, bool special = false) {
  char buf[256];
  int n = llama_token_to_piece(v, tok, buf, sizeof buf, 0, special);
  return n > 0 ? std::string(buf, n) : std::string();
}

// The text of tokens [a, b) of v in quotes, on one line (special tokens written out, line ends
// and quotes escaped): for the --requests note on where a prompt parts from the context.
static std::string quoted(const llama_vocab* vocab, const std::vector<int32_t>& v, size_t a, size_t b) {
  std::string out = "\"";
  for (size_t i = a; i < b && i < v.size(); i++)
    for (unsigned char c : piece(vocab, v[i], true)) {
      char hex[8];
      if (c == '\n') out += "\\n";
      else if (c == '\r') out += "\\r";
      else if (c == '\t') out += "\\t";
      else if (c == '"' || c == '\\') out += '\\', out += (char)c;
      else if (c < 0x20) snprintf(hex, sizeof hex, "\\x%02x", c), out += hex;
      else out += (char)c;
    }
  return out + "\"";
}

// A fatal signal (an abort from glibc's heap checks, a crash) prints, before the default action,
// where the process was (fatal.h's phase), the thread (its name: the loader's are load-die<N>),
// the expert loader's loads per die and the stack (README steps 93, 96: a rare abort at exit; no
// core is kept on this machine). Only write(), no allocation. Addresses resolve with
// addr2line -f -C -e bin-hip/ds-completion <+offset>.
static void fatal_put(const char* s) {
  ssize_t w = write(2, s, strlen(s));
  (void)w;
}
static void fatal_put_long(long v) {
  char b[24];
  int n = sizeof b;
  b[--n] = 0;
  const bool neg = v < 0;
  unsigned long u = neg ? -(unsigned long)v : (unsigned long)v;
  do b[--n] = (char)('0' + u % 10); while (u /= 10);
  if (neg) b[--n] = '-';
  fatal_put(b + n);
}
static void on_fatal(int sig) {
  char name[32] = "?";
  (void)prctl(PR_GET_NAME, name);
  const long tid = syscall(SYS_gettid);
  fatal_put("# fatal signal ");
  fatal_put_long(sig);
  fatal_put("; phase: ");
  fatal_put(g_fatal_phase.load(std::memory_order_relaxed));
  fatal_put("; thread: ");
  fatal_put(name);
  fatal_put(tid == (long)getpid() ? " (the main thread)" : " (not the main thread)");
  fatal_put("; loads started / finished per die:");
  for (int d = 0; d < kFatalDies; d++) {
    fatal_put(" ");
    fatal_put_long(g_fatal_loads_started[d].load(std::memory_order_relaxed));
    fatal_put("/");
    fatal_put_long(g_fatal_loads_done[d].load(std::memory_order_relaxed));
  }
  fatal_put("\n# backtrace:\n");
  void* bt[64];
  backtrace_symbols_fd(bt, backtrace(bt, 64), 2);
  signal(sig, SIG_DFL);
  raise(sig);
}

// main's first local: its destructor runs after every other local's (the model's unmap among them)
struct AfterMain {
  ~AfterMain() { fatal_phase("after main: static destructors and the libraries' exit"); }
};

// The command line, as given (parse_args); n_predict is later capped by --max-ctx.
struct Args {
  std::string model_path, prompt, mode = "raw", rt_path;
  int n_predict = 128;
  int effort = 75;  // --think's reasoning effort (encoding.py's default)
  SamplerOptions sampler;  // --temp, --top-p, --seed (sampler.h); the default is greedy
  ThinkView::Mode think_show = ThinkView::All;  // --think-show: where the reasoning is printed (think_view.h)
  // The runtime's options that an argument sets as it stands (--gpu, --placement, --moe-dies,
  // -t, --max-ctx, --prefill-chunk, --cache-*, --dspark); their defaults are RtOptions'
  // (--max-ctx: 65536, set in run()). The prompt's path comes from the three below (run()).
  RtOptions rt;
  bool profile = false;
  std::string trace_path;
  std::string route_log;
  bool max_ctx_set = false;
  bool prefill_by_layer = false;
  bool prefill_load = false;
  int prefill_load_min = -1;  // -1: the default
  bool spec = false;
  bool interactive = false;
  bool requests = false;  // --requests: prompts from stdin (docs/requests.md; README steps 152, 158, 160)
  int spec_n = 0;
  std::string spec_log_path;
  std::string token_log;     // --token-log: the token record's file (token_record.h)
  bool token_record = true;  // --no-token-record: neither the file nor the line per reply
  std::string record_path;
  std::vector<std::pair<std::string, std::string>> record_label;
};

// -1: go on; else the exit code (2: a usage error, 1: a prompt file that cannot be read)
static int parse_args(int argc, char** argv, Args& args) {
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&] { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); exit(2); } return argv[++i]; };
    if (a == "-m") args.model_path = next();
    else if (a == "-p") args.prompt = next();
    else if (a == "-f") {  // the prompt from a text file, as is (trailing newline included)
      const char* path = next();
      FILE* f = fopen(path, "rb");
      if (!f) { fprintf(stderr, "cannot read %s\n", path); return 1; }
      args.prompt.clear();
      char buf[65536];
      for (size_t n; (n = fread(buf, 1, sizeof buf, f)) > 0;) args.prompt.append(buf, n);
      fclose(f);
    }
    else if (a == "--effort") {  // --think: 1-100, or low / high / max (encoding.py: 50 / 75 / 100)
      const std::string e = next();
      args.effort = e == "low" ? 50 : e == "high" ? 75 : e == "max" ? 100 : atoi(e.c_str());
      if (args.effort < 1 || args.effort > 100) { fprintf(stderr, "--effort: 1-100, low, high or max\n"); return 2; }
    }
    else if (a == "--think-show") {  // all (default) / line / none
      if (!ThinkView::parse(next(), args.think_show)) { fprintf(stderr, "--think-show: all, line or none\n"); return 2; }
    }
    else if (a == "--chat") args.mode = "chat";
    else if (a == "--think") args.mode = "think";
    else if (a == "--requests") args.requests = true;  // runtime: requests on stdin, replies on stdout (docs/requests.md)
    else if (a == "-i" || a == "--interactive") args.interactive = true;  // runtime, --chat or --think: a session of turns on one context
    else if (a == "-n") args.n_predict = atoi(next());
    else if (a == "-t") args.rt.n_threads = atoi(next());
    else if (a == "--gpu") args.rt.gpu = atoi(next());
    else if (a == "--dspark") args.rt.dspark = next();  // the DSpark draft GGUF (alone: shadow mode, drafts measured, not used)
    else if (a == "--spec") args.spec = true;  // with --dspark: speculative decoding (the same output)
    else if (a == "--temp") args.sampler.temp = atof(next());    // 0 (default): greedy
    else if (a == "--top-p") args.sampler.top_p = atof(next());  // with --temp: the most probable tokens up to this probability
    else if (a == "--seed") args.sampler.seed = strtoull(next(), nullptr, 10);
    else if (a == "--spec-log") args.spec_log_path = next();  // per verify step: n k verify_ms draft_ms conf[0..]
    else if (a == "--spec-n") args.spec_n = atoi(next());  // fixed drafts verified per step (default: chosen per step)
    else if (a == "--placement") args.rt.placement = next();  // runtime: routed experts on GPUs (expert_pool.h)
    else if (a == "--canon") {}  // does nothing: these numerics are the only ones (step 366); accepted, as older commands have it
    else if (a == "--cache-loads") args.rt.cache_loads = atof(next());  // runtime: adaptive expert cache (expert_cache.h)
    else if (a == "--cache-period") args.rt.cache_period = atoi(next());
    else if (a == "--cache-window") args.rt.cache_window = atoi(next());
    else if (a == "--cache-min") args.rt.cache_min = atoi(next());  // runtime: a newcomer's least uses in the window
    else if (a == "--cache-wait") args.rt.cache_wait = true;
    else if (a == "--split-head") args.rt.split_head = true;  // runtime: the output head's rows over the dies (split_head.h)
    else if (a == "--reserve-gb") {  // runtime: GPU memory left free on each die; the experts take the rest
      const char* v = next();
      char* end;
      args.rt.reserve_gb = strtod(v, &end);
      if (end == v || *end || !(args.rt.reserve_gb >= 0 && args.rt.reserve_gb < 1000)) { fprintf(stderr, "--reserve-gb: GB to leave free on each GPU, 0 or more; got %s\n", v); return 2; }
    }
    else if (a == "--moe-dies") {
      args.rt.moe_dies.clear();
      for (char* q = (char*)next(); *q;) { args.rt.moe_dies.push_back((int)strtol(q, &q, 10)); if (*q == ',') q++; }
    }
    else if (a == "--profile") args.profile = true;
    else if (a == "--trace") args.trace_path = next();  // runtime: a Chrome trace of every step (ui.perfetto.dev)
    else if (a == "--rt") args.rt_path = next();
    else if (a == "--log-routing") args.route_log = next();  // runtime: every token's experts per layer
    else if (a == "--log-experts") args.rt.expert_log = next();  // runtime: every load and table change of the routed experts
    else if (a == "--max-ctx") args.max_ctx_set = true, args.rt.max_ctx = atoi(next());
    else if (a == "--prefill-chunk") args.rt.prefill_chunk = atoi(next());  // runtime: prompt tokens per forward
    else if (a == "--prefill-load") args.prefill_by_layer = args.prefill_load = true;  // runtime: and each layer's missing experts loaded before it (README steps 216, 230)
    else if (a == "--prefill-load-min") args.prefill_load_min = atoi(next());  // runtime: with --prefill-load, shorter prompts run chunk by chunk (README step 232; default 700)
    else if (a == "--prefill-layers") args.prefill_by_layer = true;  // runtime: the prompt layer by layer (README step 215)
    else if (a == "--token-log") args.token_log = next();  // runtime: a line per generated token (token_record.h)
    else if (a == "--no-token-record") args.token_record = false;
    else if (a == "--record") args.record_path = next();  // the run as one JSON object (docs/record.md)
    else if (a == "--record-label") {  // key=value[,key=value...]: the caller's names for the run, written back
      const std::string l = next();
      if (!label_add(l, args.record_label)) { fprintf(stderr, "--record-label: key=value[,key=value...], every key once; got %s\n", l.c_str()); return 2; }
    }
    else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  if (!args.token_log.empty() && !args.token_record) { fprintf(stderr, "--token-log: not with --no-token-record\n"); return 2; }
  if (args.sampler.temp < 0 || !(args.sampler.top_p > 0 && args.sampler.top_p <= 1)) { fprintf(stderr, "--temp: 0 or more; --top-p: above 0, up to 1\n"); return 2; }
  if (args.sampler.temp == 0 && args.sampler.top_p < 1) { fprintf(stderr, "--top-p needs --temp (without it the choice is greedy)\n"); return 2; }
  if (args.sampler.temp > 0)
    fprintf(stderr, "# sampling: temperature %g, top-p %g, seed %llu\n", args.sampler.temp, args.sampler.top_p, (unsigned long long)args.sampler.seed);
  if (args.rt_path.empty() && !args.model_path.empty()) {
    fprintf(stderr, "ds-completion needs --rt <dense-fp8.gguf> (QUICKSTART.md)\n");
    return 2;
  }
  if (args.interactive && args.mode == "raw") {
    fprintf(stderr, "-i needs --chat or --think\n");
    return 2;
  }
  if (args.requests && (args.mode != "raw" || !args.prompt.empty() || args.interactive ||
                        !args.record_path.empty())) {
    fprintf(stderr, "--requests: not with -p, -f, -i, --chat, --think or --record\n");
    return 2;
  }
  if (args.model_path.empty() || (args.prompt.empty() && !args.interactive && !args.requests)) {
    fprintf(stderr,
            "usage: ds-completion -m <model.gguf> --rt <dense-fp8.gguf> (-p \"prompt\" | -f prompt.txt | -i | --requests) [options]\n"
            "  the prompt's format:   --chat | --think [--effort 1-100|low|high|max] [--think-show all|line|none]\n"
            "  generation:            -n N   --temp T [--top-p P] [--seed S]   --max-ctx N   -t N\n"
            "  GPUs and experts:      --gpu D   --placement FILE [--moe-dies 0,1,2,3] [--split-head] [--reserve-gb G]\n"
            "  the expert cache:      --cache-loads R [--cache-period N] [--cache-window N] [--cache-min N] [--cache-wait]\n"
            "  speculative decoding:  --dspark <draft.gguf> --spec [--spec-n N]\n"
            "  the prompt's path:     --prefill-load [--prefill-load-min N] | --prefill-layers   --prefill-chunk N\n"
            "  looking at a run:      --profile   --trace FILE   --record FILE   --token-log FILE | --no-token-record\n"
            "what each one does, and the rest: docs/running.md, \"Options\"\n");
    return 2;
  }
  return -1;
}

// What --record writes of a turn beyond the arguments (docs/record.md).
struct RecordRun {
  const std::vector<int32_t>& toks;      // the prompt
  const std::vector<std::string>& sclk;  // the GPU clock setting as the run started
  const long long* rd;                   // [4] storage reads so far: at the start, after the load, the prompt, the generation
  double t_load, t_pp, t_tg;             // seconds: the load, the prompt, the generation
  int n_gen;
  const std::vector<int32_t>& gen;       // the generated ids (the first n_gen were printed)
  long spec_steps, spec_plain, spec_accepted;
  const std::vector<long>& spec_hist;    // verify steps by drafts verified
  double draft_ms, verify_ms;
};

// The run as one JSON object (docs/record.md, schema 1), and the file closed.
// ro: the options the runtime was made with (the prompt's path is settled in run()).
// false: the file could not be written.
static bool write_record(FILE* record, const Args& args, const RtOptions& ro, const RecordRun& r, const Runtime* rt) {
  fprintf(record, "{\n  \"schema\": 1,\n");
  fprintf(record, "  \"label\": %s,\n", label_json(args.record_label).c_str());
  fprintf(record, "  \"args\": {\"mode\": %s, \"effort\": %d, \"n\": %d, \"threads\": %d, \"runtime\": %s, \"canon\": true, \"spec\": %s,\n"
                  "           \"placement\": %s, \"cache_loads\": %g, \"cache_period\": %d, \"cache_window\": %d, \"cache_min\": %d,\n"
                  "           \"cache_wait\": %s, \"spec_n\": %d, \"temp\": %g, \"top_p\": %g, \"seed\": %llu,\n"
                  "           \"max_ctx\": %d, \"prefill_load\": %s, \"prefill_load_min\": %d, \"split_head\": %s, \"reserve_gb\": %g,\n"
                  "           \"profile\": %s, \"trace\": %s, \"spec_log\": %s, \"log_routing\": %s},\n",
          json_string(args.mode).c_str(), args.effort, args.n_predict, args.rt.n_threads, args.rt_path.empty() ? "false" : "true",
          args.spec ? "true" : "false", json_string(args.rt.placement).c_str(), args.rt.cache_loads, args.rt.cache_period, args.rt.cache_window, args.rt.cache_min,
          args.rt.cache_wait ? "true" : "false", args.spec_n, args.sampler.temp, args.sampler.top_p, (unsigned long long)args.sampler.seed,
          ro.max_ctx, ro.prefill_load ? "true" : "false", ro.prefill_load_min, rt->split_head_on() ? "true" : "false", ro.reserve_gb,  // as they took effect: an option not given has its default
          // the options that add work to a run (a record with one of them on is not a clean timing): on or off
          args.profile ? "true" : "false", args.trace_path.empty() ? "false" : "true", args.spec_log_path.empty() ? "false" : "true",
          args.route_log.empty() ? "false" : "true");
  fprintf(record, "  \"prompt\": {\"tokens\": %zu, \"hash\": \"fnv1a64:%016llx\"},\n", r.toks.size(),
          (unsigned long long)fnv1a64_ids(r.toks));
  fprintf(record, "  \"env\": {\"gpu_sclk\": %s, \"ds\": %s},\n", json_array(r.sclk).c_str(), env_ds_json().c_str());
  auto read = [&](int i) { return r.rd[i] < 0 || r.rd[i + 1] < 0 ? std::string("null") : std::to_string(r.rd[i + 1] - r.rd[i]); };
  fprintf(record, "  \"read_bytes\": {\"load\": %s, \"prompt\": %s, \"gen\": %s},\n", read(0).c_str(), read(1).c_str(), read(2).c_str());
  if (args.spec) {  // totals of the speculative loop; "verified": steps by the number of drafts verified, from 0
    fprintf(record, "  \"spec\": {\"steps\": %ld, \"plain_steps\": %ld, \"accepted\": %ld, \"verified\": %s, \"draft_ms\": %.1f, \"verify_ms\": %.1f},\n",
            r.spec_steps, r.spec_plain, r.spec_accepted, json_array(r.spec_hist).c_str(), r.draft_ms, r.verify_ms);
  } else {
    fprintf(record, "  \"spec\": null,\n");
  }
  {  // routed experts: uses by where they ran (prompt, generation and rejected drafts), the placement, the cache
    const Runtime::ExpertStats es = rt->expert_stats();
    fprintf(record, "  \"experts\": {\"gpu_uses\": %ld, \"cpu_uses\": %ld, \"dies\": %s, \"placed\": %s,\n               \"cache\": ",
            rt->total_gpu_experts, rt->total_cpu_experts, json_array(es.dies).c_str(), json_array(es.placed).c_str());
    if (es.has_cache) {  // loads_started_by_die: in the order of "dies"; the home die takes none (README step 86)
      fprintf(record, "{\"rebalances\": %ld, \"swaps_planned\": %ld, \"loads_started\": %ld, \"loads_published\": %ld,\n"
                      "                         \"loads_started_by_die\": %s}},\n",
              es.cache.rebalances, es.cache.swaps_planned, es.cache.loads_started, es.cache.loads_published, json_array(es.cache.started_by_die).c_str());
    }
    else
      fprintf(record, "null},\n");
  }
  {  // the generation as values: the ids printed, in order (not the end-of-sequence id that stopped it)
    const std::vector<int32_t> printed(r.gen.begin(), r.gen.begin() + std::min((size_t)r.n_gen, r.gen.size()));
    fprintf(record, "  \"output\": {\"tokens\": %zu, \"hash\": \"fnv1a64:%016llx\"},\n", printed.size(),
            (unsigned long long)fnv1a64_ids(printed));
  }
  fprintf(record, "  \"counters\": {\"load_s\": %.3f, \"prompt_s\": %.4f, \"prompt_tps\": %.3f, \"gen_tokens\": %d, \"gen_s\": %.4f, \"gen_tps\": %.3f}\n}\n",
          r.t_load, r.t_pp, r.toks.size() / r.t_pp, r.n_gen, r.t_tg, r.n_gen > 0 ? r.n_gen / r.t_tg : 0.0);
  return fclose(record) == 0;
}

// What one turn's generation did (a run without -i is one turn).
// --requests: SIGUSR1 stops the request being generated (docs/requests.md, README step 154).
// Set by the handler, read by the two generation loops between steps, cleared as a request is read.
static volatile sig_atomic_t g_cancel = 0;

struct Turn {
  int n_gen = 0;             // tokens printed
  bool hit_eos = false;
  bool cancelled = false;    // stopped by g_cancel
  std::vector<int32_t> gen;  // the generated ids (the plain loop also keeps the end-of-sequence id that ended it)
  // shadow mode (--dspark without --spec): after every generated token, the draft's guesses for the
  // tokens after it; compared with what the main model then generates (nothing is skipped or verified)
  std::vector<std::vector<int32_t>> drafts;
  std::vector<std::vector<float>> confs;
  double draft_ms = 0;
  // --spec: verify steps, drafts accepted, the time in verify steps, the steps by drafts verified,
  // the steps without a draft
  long spec_steps = 0, spec_accepted = 0;
  double verify_ms = 0;
  std::vector<long> spec_hist;
  long spec_plain = 0;
  ThinkView* view = nullptr;  // prints the reply
  TokenRecord* rec = nullptr;

  // How the reply ended, in the words of --requests' "end" line: "cancel" (g_cancel), "eos" (the
  // model ended it) or "length" (-n). The two loops note the model's end differently: the
  // speculative one sets hit_eos, the plain one keeps the end-of-sequence id as gen's last,
  // after the n_gen that were printed.
  const char* stop(int eos) const {
    if (cancelled) return "cancel";
    const bool ended = hit_eos || (!gen.empty() && gen.back() == eos && (int)gen.size() > n_gen);
    return ended ? "eos" : "length";
  }
};

// --spec: generation by speculative decoding. logits: the prompt's last; first: a session's first turn
// (its logs are opened anew); pending: what was printed but not yet run through the model.
static void generate_spec(Runtime* rt, const Args& args, const llama_vocab* vocab, int eos, const std::vector<float>& logits, bool first,
                          std::vector<int32_t>& pending, Turn& turn) {
  // speculative decoding: draft from the anchor (the last emitted token, not yet run),
  // verify [anchor, drafts], keep the matching prefix plus the main model's own next token;
  // prints exactly what the plain loop prints. With --temp the main model's token at a position
  // is the sampler's (keyed by the position, so the same as in the plain loop), from the
  // chunk's logits on the host; a draft is accepted if it is that token (README step 150).
  const bool sampling = args.sampler.temp > 0;
  rt->keep_verify_logits = sampling;
  SamplerScratch scratch;
  const int V = (int)logits.size();
  const bool recording = turn.rec->on;
  SampleMargin near{};
  int32_t anchor = sample_token(logits.data(), V, args.sampler, rt->n_past(), &scratch, recording ? &near : nullptr);
  if (recording) turn.rec->token(rt->n_past(), anchor, row_hash(logits.data(), V), near, {0, 0, 0}, 0);
  std::vector<SampleMargin> nears(rt->draft_block() + 1);  // of the step's rows
  auto emit = [&](int32_t t) {  // false: stop
    if (t == eos) turn.hit_eos = true;
    if (t == eos || turn.n_gen >= args.n_predict) return false;
    turn.view->token(t, piece(vocab, t, args.requests));
    turn.gen.push_back(t);
    turn.n_gen++;
    return turn.n_gen < args.n_predict;
  };
  const char* log_mode = first ? "w" : "a";  // a session's later turns add to the logs
  FILE* spec_log = args.spec_log_path.empty() ? nullptr : fopen(args.spec_log_path.c_str(), log_mode);
  // README step 92: per verify step the draft's token ids and the ids it emitted (a study of the
  // draft's head over part of the vocabulary: results/decode-next/draft_vocab_sim.py)
  FILE* tok_log = getenv("DS_DRAFT_TOKEN_LOG") ? fopen(getenv("DS_DRAFT_TOKEN_LOG"), log_mode) : nullptr;
  if (tok_log) fprintf(tok_log, "# n_verified accepted verify_ms draft_ms | drafted ids (all of the block; none on a plain step) | emitted ids\n");
  if (spec_log) fprintf(spec_log, "# n_verified accepted verify_ms draft_ms conf[0..block)\n");
  // Draft length per step (unless --spec-n): the confidence head's sigmoid is the chance a draft
  // is accepted given the earlier ones were (calibrated: results/spec-conf/spec_conf.py, README step 25);
  // verify the n in 0..5 with the most expected tokens per ms, (1 + p0 + p0 p1 + ...) /
  // (draft + verify(n)); n = 0 is a plain step. Verify cost: a line a + b n, fitted by weighted
  // least squares to this run's steps (weights decay by 0.97 per step, ~30 steps) plus a weak
  // prior, 52 + 28 n ms (sclk 2, study30) at n = 0..5 with a total weight of 3 steps at the
  // start, its own weight decaying 0.9 per step: the cost depends on the settings (the cache,
  // the clock), so the prior must not keep its weight once the run's own steps say otherwise.
  // A line, not one average per n: every step then updates the cost of every n, including
  // those the rule has not tried lately (with a good expert cache the per-token cost is lower).
  const int n_max = rt->draft_block();
  struct Fit { double w = 0, n = 0, t = 0, nn = 0, nt = 0; } obs, prior;
  for (int n = 0; n <= n_max; n++) {
    const double w = 3.0 / (n_max + 1), t = 52.0 + 28.0 * n;
    prior.w += w; prior.n += w * n; prior.t += w * t; prior.nn += w * n * n; prior.nt += w * n * t;
  }
  std::vector<double> verify_cost(n_max + 1);
  auto refit = [&] {
    const Fit f{obs.w + prior.w, obs.n + prior.n, obs.t + prior.t, obs.nn + prior.nn, obs.nt + prior.nt};
    const double b = (f.w * f.nt - f.n * f.t) / (f.w * f.nn - f.n * f.n), a = (f.t - b * f.n) / f.w;
    for (int n = 0; n <= n_max; n++) verify_cost[n] = a + b * n;
  };
  refit();
  double draft_cost = 12.0;
  std::vector<long> n_hist(verify_cost.size(), 0);
  auto choose_n = [&](const std::vector<float>& conf) {
    int best_n = 0;
    double best = -1, run = 1, expect = 1;
    for (int n = 0; n < (int)verify_cost.size(); n++) {
      if (n > 0) {
        run *= 1.0 / (1.0 + std::exp(-(double)conf[n - 1]));
        expect += run;
      }
      const double rate = expect / (draft_cost + verify_cost[n]);
      if (rate > best) { best = rate; best_n = n; }
    }
    return best_n;
  };
  // Backoff: after a step that chose n = 0, the next 1, 2, 4, .. (at most 8) steps are plain,
  // without drafting at all (the 12 ms draft would likely be wasted again); any step that
  // verifies a draft resets it. The draft's window is fed by every committed position either
  // way.
  int backoff = 0, skip = 0;
  long plain_steps = 0;
  if (g_cancel) {
    turn.cancelled = true;
  } else if (emit(anchor)) {
    Clock::time_point t_emit, td_start;
    bool have_t_emit = false;
    for (;;) {
      if (g_cancel) {  // between steps: everything printed is committed but the anchor
        turn.cancelled = true;
        break;
      }
      DraftResult d;
      double dms = 0;
      int n_verify = 0;
      td_start = Clock::now();
      if (skip > 0) {
        skip--;
        plain_steps++;
        d.ids = {anchor};
      } else {
        auto td = Clock::now();
        d = rt->draft(anchor);
        dms = ms_since(td);
        turn.draft_ms += dms;
        draft_cost += 0.1 * (dms - draft_cost);
        n_verify = args.spec_n > 0 ? args.spec_n : choose_n(d.conf);
        if (args.spec_n == 0) {
          backoff = n_verify == 0 ? std::min(backoff == 0 ? 1 : 2 * backoff, 8) : 0;
          skip = backoff;
        }
      }
      std::vector<int32_t> chunk(d.ids.begin(), d.ids.end());  // [anchor, drafts]
      if ((int)chunk.size() > n_verify + 1) chunk.resize(n_verify + 1);  // verify only the first n drafts
      const int room = args.rt.max_ctx - rt->n_past();
      if ((int)chunk.size() > room) chunk.resize(std::max(room, 1));
      auto tv = Clock::now();
      if (have_t_emit) rt->trace_host("after commit: emit the tokens", t_emit, td_start, 3);  // README step 86
      const uint64_t p0 = rt->n_past();  // the anchor's position; the token after chunk[i] is at p0 + i + 1
      std::vector<int32_t> next = rt->verify(chunk);
      if (sampling) {  // (counted in the verify's time: the draft-length rule's cost per token has it)
        const auto ts = Clock::now();
        // one after another, up to the first draft that is not the sampled token: the rows after
        // it are not used (README step 151: cheaper than six threads woken for six draws)
        for (size_t i = 0; i < chunk.size(); i++) {
          next[i] = sample_token(rt->verify_logits(i), V, args.sampler, p0 + i + 1, &scratch, recording ? &nears[i] : nullptr);
          if (i + 1 < chunk.size() && next[i] != chunk[i + 1]) break;
        }
        rt->trace_host("after verify: sample", ts, Clock::now(), 3);
      }
      const auto tv1 = Clock::now();
      const double vms = std::chrono::duration<double, std::milli>(tv1 - tv).count();
      turn.verify_ms += vms;
      int k = 0;
      while (k + 1 < (int)chunk.size() && chunk[k + 1] == next[k]) k++;
      {
        const double nv = chunk.size() - 1;
        obs = {0.97 * obs.w + 1, 0.97 * obs.n + nv, 0.97 * obs.t + vms, 0.97 * obs.nn + nv * nv, 0.97 * obs.nt + nv * vms};
        prior = {0.9 * prior.w, 0.9 * prior.n, 0.9 * prior.t, 0.9 * prior.nn, 0.9 * prior.nt};
        refit();
      }
      n_hist[chunk.size() - 1]++;
      if (args.profile) {
        fprintf(stderr, "\n# verify %d tokens: %.1f ms (cpu experts %.1f; experts gpu %d cpu %d); GPU timeline:", (int)chunk.size(),
                rt->last.total_ms, rt->last.cpu_moe_ms, rt->last.gpu_experts, rt->last.cpu_experts);
        for (auto& [g, ms] : rt->last_groups) fprintf(stderr, " %s %.1f", g.c_str(), ms);
      }
      if (spec_log && !d.conf.empty()) {
        fprintf(spec_log, "%d %d %.2f %.2f", (int)chunk.size() - 1, k, vms, dms);
        for (float c : d.conf) fprintf(spec_log, " %.4f", c);
        fprintf(spec_log, "\n");
      }
      if (tok_log) {
        fprintf(tok_log, "%d %d %.2f %.2f |", (int)chunk.size() - 1, k, vms, dms);
        for (size_t i = 1; i < d.ids.size(); i++) fprintf(tok_log, " %d", d.ids[i]);
        fprintf(tok_log, " |");
        for (int i = 0; i <= k; i++) fprintf(tok_log, " %d", next[i]);
        fprintf(tok_log, "\n");
      }
      rt->trace_host("after verify: draft rule, logs", tv1, Clock::now(), 3);
      // the context keeps exactly what is printed: accepted drafts only up to an end of sequence
      // among them and up to -n's limit (the output is the same; an -i session continues from it)
      int keep = std::min(k, args.n_predict - turn.n_gen - 1);
      for (int i = 0; i < keep; i++)
        if (next[i] == eos) keep = i;
      if (recording) {
        for (int i = 0; i <= keep; i++) {
          const RowPick& r = rt->verify_pick(i);
          if (!sampling) nears[i] = {(double)r.v - r.v2, r.id2};
          turn.rec->token(p0 + i + 1, next[i], sampling ? row_hash(rt->verify_logits(i), V) : r.hash, nears[i],
                          {turn.spec_steps + 1, (int)chunk.size() - 1, rt->last.cpu_experts}, i);
        }
        turn.rec->step_done();
      }
      rt->commit(keep + 1);
      t_emit = Clock::now();
      have_t_emit = true;
      turn.spec_steps++;
      turn.spec_accepted += k;
      bool go = true;
      for (int i = 0; i <= keep && go; i++) go = emit(next[i]);
      if (!go) break;
      anchor = next[keep];
    }
  }
  if (!turn.hit_eos && !turn.gen.empty()) pending = {turn.gen.back()};  // stopped by -n: printed, not yet run
  if (spec_log) fclose(spec_log);
  if (tok_log) fclose(tok_log);
  turn.spec_hist = n_hist;
  turn.spec_plain = plain_steps;
  fprintf(stderr, "\n# drafts verified per step:");
  for (size_t n = 0; n < n_hist.size(); n++) fprintf(stderr, " %zu: %ld", n, n_hist[n]);
  fprintf(stderr, " (of the 0s, %ld plain steps without a draft); verify cost fit %.1f + %.1f n ms", plain_steps,
          verify_cost[0], verify_cost[1] - verify_cost[0]);
}

// Plain generation, a token per step, greedy or sampled (--temp): on the runtime (with a draft
// loaded, in shadow mode). pos: the context's length as the loop starts,
// which is the first generated token's position (the sampler's random number is keyed by it).
static void generate_plain(Runtime* rt, const Args& args, const llama_vocab* vocab, int eos, std::vector<float>& logits,
                           uint64_t pos, std::vector<int32_t>& pending, Turn& turn) {
  for (; turn.n_gen < args.n_predict; turn.n_gen++, pos++) {
    if (g_cancel) {
      turn.cancelled = true;
      break;
    }
    SampleMargin near{};
    const int32_t next = sample_token(logits.data(), (int)logits.size(), args.sampler, pos, nullptr, turn.rec->on ? &near : nullptr);
    if (turn.rec->on) {
      turn.rec->token(pos, next, row_hash(logits.data(), (int)logits.size()), near, {turn.n_gen, 0, turn.n_gen ? rt->last.cpu_experts : 0}, 0);
      turn.rec->step_done();
    }
    turn.gen.push_back(next);
    if (next == eos) break;
    turn.view->token(next, piece(vocab, next, args.requests));
    if (turn.n_gen + 1 == args.n_predict) { turn.n_gen++; pending = {next}; break; }
    if (rt->has_draft()) {
      auto td = Clock::now();
      DraftResult d = rt->draft(next);
      turn.draft_ms += ms_since(td);
      turn.drafts.emplace_back(d.ids.begin() + 1, d.ids.end());
      turn.confs.push_back(d.conf);
    }
    logits = rt->decode(next);
    if (args.profile) {
      fprintf(stderr, "\n# step %d: %.1f ms (cpu experts %.1f, waiting for the GPU %.1f; experts gpu %d cpu %d); GPU timeline:",
              turn.n_gen, rt->last.total_ms, rt->last.cpu_moe_ms, rt->last.wait_ms, rt->last.gpu_experts, rt->last.cpu_experts);
      for (auto& [g, ms] : rt->last_groups) fprintf(stderr, " %s %.1f", g.c_str(), ms);
    }
  }
}

// Shadow mode's result: how many of each draft's tokens the main model then generated.
// -i: the next line of stdin without its line end; empty for an empty line and at the end of input
static std::string read_user_line() {
  char* line = nullptr;
  size_t cap = 0;
  ssize_t len = getline(&line, &cap, stdin);
  while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) len--;
  const std::string user(line ? line : "", len > 0 ? len : 0);
  free(line);
  return user;
}

// --requests: the next line of stdin that is not empty (empty lines may stand between requests),
// without its line end; empty at the end of input
static std::string read_request_line() {
  std::string head;
  for (int c; (c = getchar()) != EOF;) {
    if (c == '\n') {
      if (head.empty()) continue;
      break;
    }
    head += (char)c;
  }
  return head;
}

// how many of their first tokens two sequences share
static size_t common_prefix(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
  size_t i = 0;
  while (i < a.size() && i < b.size() && a[i] == b[i]) i++;
  return i;
}

// --requests (README step 164): the prompt and the context have the same first `at` tokens and
// differ after them. Prints that place on stderr, with the tokens around it as text. Prints
// nothing when the context has no more than those `at` tokens: the prompt has it as a prefix.
static void report_prefix_mismatch(const llama_vocab* vocab, const std::vector<int32_t>& ctx, const std::vector<int32_t>& toks, size_t at) {
  const size_t kShow = 8;  // tokens of text on each side of the place
  if (at >= ctx.size()) return;
  if (at < toks.size())
    fprintf(stderr, "# context: they part at token %zu: the context has %d %s, the prompt %d %s; before it %s, then the context %s, the prompt %s\n", at,
            ctx[at], quoted(vocab, ctx, at, at + 1).c_str(), toks[at], quoted(vocab, toks, at, at + 1).c_str(),
            quoted(vocab, toks, at - std::min(at, kShow), at).c_str(), quoted(vocab, ctx, at, at + kShow).c_str(),
            quoted(vocab, toks, at, at + kShow).c_str());
  else
    fprintf(stderr, "# context: the prompt ends inside the context, at token %zu; the context goes on %s\n", at, quoted(vocab, ctx, at, at + kShow).c_str());
}

// --requests: a request's first line, "gen n=N [temp=T] [top_p=P] [seed=S] [keep=0|1] bytes=B"
// (docs/requests.md). The values are as written: their ranges are the caller's to check, after
// it has read the prompt's bytes.
struct RequestHead {
  long n = -1, bytes = -1, keep = 1;
  long spans = -1;  // the bytes of the spans' list after the prompt; -1: none, every special token's spelling is that token
  SamplerOptions sampler;
};

// -> empty, or what is wrong with the line: an unknown first word, a field that is unknown or not
// a number, no bytes=. After such a line the input cannot be followed (run()).
static std::string parse_request_head(const std::string& head, RequestHead& rq) {
  std::istringstream in(head);
  std::string w;
  in >> w;
  if (w != "gen") return "unknown request (expected: gen n=N [temp=T] [top_p=P] [seed=S] [keep=0|1] bytes=B [spans=K])";
  while (in >> w) {
    const size_t eq = w.find('=');
    const std::string k = w.substr(0, eq), v = eq == std::string::npos ? "" : w.substr(eq + 1);
    char* end = nullptr;
    if (k == "n") rq.n = strtol(v.c_str(), &end, 10);
    else if (k == "bytes") rq.bytes = strtol(v.c_str(), &end, 10);
    else if (k == "spans") rq.spans = strtol(v.c_str(), &end, 10);
    else if (k == "keep") rq.keep = strtol(v.c_str(), &end, 10);
    else if (k == "temp") rq.sampler.temp = strtof(v.c_str(), &end);
    else if (k == "top_p") rq.sampler.top_p = strtof(v.c_str(), &end);
    else if (k == "seed") rq.sampler.seed = strtoull(v.c_str(), &end, 10);
    if (!end || end == v.c_str() || *end) return "bad field " + w;
  }
  if (rq.bytes < 0) return "no bytes= in the request";
  if (head.find(" spans=") != std::string::npos && rq.spans < 0) return "bad field spans";
  return "";
}

// --requests: one request from stdin, "gen n=N [temp=T] [top_p=P] [seed=S] [keep=0|1] bytes=B [spans=K]"
// and then B bytes: the whole prompt as text, special tokens written out, the first one included;
// with spans=K, K more bytes: which byte ranges of the text are special tokens ("0-21 40-52"),
// everything else being text (src/prompt_tokens.h).
// A mistake is answered on stdout here.
//   Run:  rq has the request's values and toks its prompt
//   Next: a value out of range, or the prompt (empty, too long): answered; its bytes were read,
//         so the next request follows
//   End:  the input ended (the run's normal end), or a header was not understood
enum class Request { Run, Next, End };
//   text, spans: the prompt as it came, for keep_own_tokens() (spans: only when the request had them)
//   ctx: the context's tokens. A prompt with spans that goes on from them, as a conversation's next
//   turn does, has only its new text tokenized (step 395: all of it took 0.5 s at 257,000 tokens)
static Request read_request(const llama_vocab* vocab, int max_ctx, const std::vector<int32_t>& ctx, RequestHead& rq, std::vector<int32_t>& toks, std::string& text, Spans& spans) {
  const std::string head = read_request_line();
  if (head.empty()) return Request::End;
  std::string err = parse_request_head(head, rq);
  const long n = rq.n, bytes = rq.bytes;
  const SamplerOptions& so = rq.sampler;
  if (!err.empty()) {
    // A header that was not understood (an unknown first word, a field that is unknown or not a
    // number, no length): where its prompt ends is not known, or not to be trusted, so the input
    // cannot be followed any further. (Until step 183 a bad field after bytes= was answered
    // without reading the prompt, which was then read as the next header.)
    printf("error %s; closing\n", err.c_str());
    fflush(stdout);
    return Request::End;
  }
  text.assign(bytes, '\0');
  spans.clear();
  if (fread(text.data(), 1, bytes, stdin) != (size_t)bytes) return Request::End;  // the input ended inside a prompt
  std::string span_list(rq.spans > 0 ? rq.spans : 0, '\0');
  if (fread(span_list.data(), 1, span_list.size(), stdin) != span_list.size()) return Request::End;
  if (n < 1) err = "n: 1 or more";
  if (err.empty() && (so.temp < 0 || !(so.top_p > 0 && so.top_p <= 1))) err = "temp: 0 or more; top_p: above 0, up to 1";
  if (err.empty()) {
    if (rq.spans < 0) {
      toks = tokenize_text(vocab, text);
    } else {
      err = parse_spans(span_list, bytes, spans);
      const bool after = err.empty() && rq.keep && tokenize_after(vocab, ctx, text, spans, toks, /*at_edge*/ true) && (int)toks.size() < max_ctx;
      if (err.empty() && !after) err = tokenize_spans(vocab, text, spans, toks);
    }
    if (err.empty() && toks.empty()) err = "an empty prompt";
    if (err.empty() && (int)toks.size() >= max_ctx) err = "the prompt is " + std::to_string(toks.size()) + " tokens; --max-ctx is " + std::to_string(max_ctx);
  }
  if (!err.empty()) {
    printf("error %s\n", err.c_str());
    fflush(stdout);
    return Request::Next;
  }
  return Request::Run;
}

// --requests, step 343: a prompt whose text goes on from the context's text, while its tokens do
// not go on from the context's tokens. A model's reply need not be split as the tokenizer splits
// the same text ("k" "Bos" where the tokenizer has "kB" "os"), and when that reply comes back as
// text in the next prompt, the tokenizer's reading parts from what the context holds: without
// this the whole conversation after the saved point ran again (21 minutes for 111,000 tokens,
// once in 88 turns). The context's own tokens are what the model wrote and saw, so they stay,
// and only the text after them is tokenized. For a request with spans: tokenize_after() needs
// them to tell a special token from its spelling. When the context ends at a span's edge,
// read_request() has done this already (step 395); left for here is a context that ends inside text. -> true: toks is the context's tokens and the rest.
static bool keep_own_tokens(const llama_vocab* vocab, const std::vector<int32_t>& ctx, const std::string& text, const Spans& spans,
                            int max_ctx, std::vector<int32_t>& toks) {
  const size_t at = common_prefix(ctx, toks);
  if (ctx.empty() || at == ctx.size() || at == toks.size()) return false;  // it goes on already, or ends inside the context
  std::vector<int32_t> own;
  if (!tokenize_after(vocab, ctx, text, spans, own) || (int)own.size() >= max_ctx) return false;
  const size_t kShow = 4;
  fprintf(stderr, "# context: the prompt's text goes on from the context's text, in other tokens from token %zu on: the context has %s, the tokenizer %s; "
                  "the context's own %zu tokens stay (the prompt: %zu tokens, %zu by the tokenizer)\n",
          at, quoted(vocab, ctx, at, at + kShow).c_str(), quoted(vocab, toks, at, at + kShow).c_str(), ctx.size(), own.size(), toks.size());
  toks.swap(own);
  return true;
}

// --requests: where a request's prompt starts in the context the engine has kept, in `how`:
// "continue" (after everything there), "saved" (at the saved point) or "empty"; kept: the
// prompt's first tokens that do not run again; save_at: where this prompt puts the saved point
// (0: nowhere); n_ctx, with_ctx: the context's tokens and how many of them the prompt starts with
struct RequestStart {
  const char* how = "empty";
  size_t kept = 0, save_at = 0, n_ctx = 0, with_ctx = 0;
};

// README step 158: the context still holds the last request's prompt and the tokens of its
// reply that were run. A prompt that starts with all of them goes on from there: only its
// other tokens run, and the reply is the same (the state at a position does not depend on
// how the tokens before it were split into forwards). Any other prompt: the empty context.
// README step 160: a prompt that does not go on from the context may still share its start
// with it (another conversation with the same system prompt and tools). The runtime's
// second saved point is put at the end of what two such prompts share, when the second of
// them runs; a later prompt that starts with those tokens returns to it. It stays where it
// is until a prompt comes that does not start with its tokens: that one runs from the
// empty context over the positions before the point, which ends the point (rt.h, mark).
// README step 164: the choice is reported, in the "prompt" line (ctx, common, how) and on
// stderr, with the tokens around the place where the prompt parts from the context.
// Reports the choice on stderr, ends the saved point if the prompt does not start with its tokens
// (`saved`: the tokens before it), and rewinds the runtime to where the prompt starts.
static RequestStart start_request(Runtime* rt, const llama_vocab* vocab, const std::vector<int32_t>& toks, bool keep,
                                                   std::vector<int32_t>& saved) {
  const size_t kMinSaved = 64;  // the fewest tokens worth a saved point
  RequestStart c;
  const std::vector<int32_t>& ctx = rt->tokens();
  auto common = [&](const std::vector<int32_t>& a) { return common_prefix(a, toks); };
  c.n_ctx = ctx.size();
  c.with_ctx = common(ctx);
  std::string note;  // what becomes of the saved point
  if (!saved.empty() && common(saved) < saved.size()) {
    note = "; the saved point at " + std::to_string(saved.size()) + " ends (the prompt starts with " + std::to_string(common(saved)) + " of its tokens)";
    saved.clear();
  }
  const bool go_on = keep && !ctx.empty() && c.with_ctx == ctx.size() && ctx.size() < toks.size();
  const bool to_saved = !go_on && keep && !saved.empty() && saved.size() < toks.size();
  if (go_on) {
    c.how = "continue";
    c.kept = ctx.size();
  } else if (to_saved) {
    c.how = "saved";
    c.kept = saved.size();
  } else {
    c.kept = 0;
    if (keep && saved.empty() && c.with_ctx >= kMinSaved && c.with_ctx < toks.size()) c.save_at = c.with_ctx;
  }
  if (ctx.empty()) fprintf(stderr, "# context: empty; the prompt has %zu tokens: ", toks.size());
  else fprintf(stderr, "# context: held %zu tokens, the prompt (%zu tokens) starts with %s%zu of them: ", c.n_ctx, toks.size(), c.with_ctx == c.n_ctx ? "all " : "", c.with_ctx);
  if (go_on) fprintf(stderr, "it goes on from the context (%zu kept)", c.kept);
  else if (to_saved) fprintf(stderr, "it returns to the saved point (%zu kept)", c.kept);
  else fprintf(stderr, "it starts on the empty context%s%s", !keep ? " (keep=0)" : !ctx.empty() && c.with_ctx == toks.size() ? " (it has no token after the context's)" : "",
               c.save_at ? ("; a point is saved at " + std::to_string(c.save_at)).c_str() : "");
  fprintf(stderr, "%s\n", note.c_str());
  report_prefix_mismatch(vocab, ctx, toks, c.with_ctx);
  if (to_saved) rt->rewind(1);  // (after the lines above: ctx is the runtime's own)
  else if (!go_on) rt->rewind();
  return c;
}

static const std::string kBos = "<｜begin▁of▁sentence｜>";

// A user turn as encoding.py renders it, in tokens; the first one carries BOS and, with --think,
// the effort. The template's special tokens are tokens; the user's text is text, whatever it
// spells: a line with "</think>" or "<｜User｜>" in it is those characters (step 340; as the 1214
// release's tokenize_prompt reads a prompt, here for any model).
static std::vector<int32_t> turn_tokens(const llama_vocab* vocab, const Args& args, const std::string& user, bool first) {
  std::string text;
  Spans spans;
  const auto special = [&](const std::string& token) {
    spans.emplace_back((long)text.size(), (long)(text.size() + token.size()));
    text += token;
  };
  if (first) special(kBos);
  if (first && args.mode == "think") {
    special("<｜System｜>");
    text += "Reasoning Effort: " + std::to_string(args.effort) + " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
  }
  special("<｜User｜>");
  text += user;
  special("<｜Assistant｜>");
  special(args.mode == "think" ? "<think>" : "</think>");
  std::vector<int32_t> toks;
  const std::string err = tokenize_spans(vocab, text, spans, toks);
  if (!err.empty()) {  // (a template token that this vocabulary does not have: not this model's file)
    fprintf(stderr, "the chat template: %s\n", err.c_str());
    exit(1);
  }
  return toks;
}

// -i: what one turn leaves for the next (run() says how a session's turns follow each other)
struct Session {
  int32_t think_end;  // the token </think>
  int eos;
  int n_predict;      // -n: for every turn, as far as the context has room
  std::vector<int32_t> answer;   // --think: the last reply after its </think>
  std::vector<int32_t> pending;  // printed by the last turn but not yet run through the model (it stopped at -n)
};

// -i: the next turn. Reads the user's line and puts in toks what has to run before the reply:
// what the last turn left (with --think: back to its mark, then </think> and its answer; else
// the tokens it printed but did not run), the end of sequence, the new turn's text. Sets
// args.n_predict for the turn. -> false: the session ends (an empty line, the end of input, or
// no room left in the context)
static bool read_turn(Runtime* rt, Args& args, const llama_vocab* vocab, Session& sess, bool first, std::vector<int32_t>& toks) {
  fprintf(stderr, "\n> ");
  const std::string user = read_user_line();
  if (user.empty()) return false;
  if (args.mode == "think" && !first) {
    rt->rewind();
    toks = {sess.think_end};
    toks.insert(toks.end(), sess.answer.begin(), sess.answer.end());
  } else {
    toks = sess.pending;
  }
  sess.pending.clear();
  if (!first) toks.push_back(sess.eos);
  const std::vector<int32_t> turn = turn_tokens(vocab, args, user, first);
  toks.insert(toks.end(), turn.begin(), turn.end());
  const int room = args.rt.max_ctx - rt->n_past() - (int)toks.size();
  if (room < 1) { fprintf(stderr, "# the context is full (--max-ctx %d)\n", args.rt.max_ctx); return false; }
  args.n_predict = std::min(sess.n_predict, room);
  return true;
}

static void report_shadow(const Turn& turn) {
  if (turn.drafts.empty()) return;
  // draft g (anchor = gen[g]) guesses gen[g + 1 ..]; its accepted length = the matching prefix
  const int B = (int)turn.drafts[0].size();
  std::vector<int> hist(B + 1, 0);
  long n = 0, acc_sum = 0;
  std::vector<long> pos_ok(B, 0), pos_n(B, 0);
  for (size_t g = 0; g < turn.drafts.size(); g++) {
    if (g + B >= turn.gen.size()) break;  // only drafts whose whole block can be checked
    int a = 0;
    while (a < B && turn.drafts[g][a] == turn.gen[g + 1 + a]) a++;
    hist[a]++;
    acc_sum += a;
    n++;
    for (int k = 0; k < B; k++) { pos_n[k]++; pos_ok[k] += turn.drafts[g][k] == turn.gen[g + 1 + k]; }
  }
  if (n > 0) {
    fprintf(stderr, "# dspark shadow: %ld drafts of %d; accepted prefix mean %.2f -> %.2f tokens per main step; %.1f ms per draft\n",
            n, B, (double)acc_sum / n, 1.0 + (double)acc_sum / n, turn.draft_ms / turn.drafts.size());
    fprintf(stderr, "#   accepted 0..%d:", B);
    for (int a = 0; a <= B; a++) fprintf(stderr, " %d", hist[a]);
    fprintf(stderr, "\n#   per position correct:");
    for (int k = 0; k < B; k++) fprintf(stderr, " %.0f%%", 100.0 * pos_ok[k] / pos_n[k]);
    fprintf(stderr, "\n");
  }
}

// A turn's tokens and seconds, for its reports: the prompt's tokens, how many of them the context
// already held (--requests), the tokens before the saved point, the prompt's and the generation's time.
struct TurnStats {
  size_t prompt, kept, saved;
  double prompt_s, gen_s;
};

// What is printed when a turn or a request ends. On stdout: the line that ends it (--requests:
// the protocol's "end" line, docs/requests.md; otherwise a newline after the reply). On stderr:
// the speculation's counts, the reasoning's line if the reply ended inside its reasoning, the
// draft's shadow statistics, where the routed experts ran, the speeds.
static void report_turn(const Runtime& rt, bool requests, ThinkView& view, const Turn& turn, int eos, const TurnStats& n) {
  if (turn.spec_steps)
    fprintf(stderr, "\n# speculative: %ld verify steps, %.2f drafts accepted per step, %.2f tokens per step; draft %.1f ms per step\n",
            turn.spec_steps, (double)turn.spec_accepted / turn.spec_steps, (double)turn.n_gen / turn.spec_steps, turn.draft_ms / turn.spec_steps);
  // A reply that ended inside its reasoning (cut by -n, say) has not had its "# reasoning: N tokens"
  // line (think_view.h): it is printed here, with "not finished". After the line above, which
  // begins by ending the generation loop's last stderr line.
  view.end();
  if (requests) {
    printf("end stop=%s prompt_tokens=%zu kept=%zu saved=%zu gen_tokens=%d prompt_s=%.4f gen_s=%.4f\n", turn.stop(eos),
           n.prompt, n.kept, n.saved, turn.n_gen, n.prompt_s, n.gen_s);
  } else {
    printf("\n");
  }
  fflush(stdout);
  report_shadow(turn);
  const long routed = rt.total_gpu_experts + rt.total_cpu_experts;
  if (routed > 0) {  // the prompts' tokens and the rest (generation, with the drafts that were not kept) apart
    const long p_gpu = rt.prompt_gpu_experts, p_all = p_gpu + rt.prompt_cpu_experts;
    const long g_gpu = rt.total_gpu_experts - p_gpu, g_all = routed - p_all;
    fprintf(stderr, "# routed experts on GPUs:");
    if (p_all) fprintf(stderr, " the prompt %.1f%% (%ld of %ld)%s", 100.0 * p_gpu / p_all, p_gpu, p_all, g_all ? "," : "");
    if (g_all) fprintf(stderr, " generation %.1f%% (%ld of %ld)", 100.0 * g_gpu / g_all, g_gpu, g_all);
    fprintf(stderr, "\n");
  }
  turn.rec->end();
  if (n.kept) fprintf(stderr, "# prompt: %zu of its %zu tokens were in the context\n", n.kept, n.prompt);
  fprintf(stderr, "# prompt: %zu tokens in %.2f s = %.2f t/s; generation: %d tokens in %.2f s = %.2f t/s\n",
          n.prompt - n.kept, n.prompt_s, (n.prompt - n.kept) / n.prompt_s, turn.n_gen, n.gen_s, turn.n_gen > 0 ? turn.n_gen / n.gen_s : 0.0);
}

static int run(int argc, char** argv) {
  AfterMain after_main;
  {
    void* bt[1];
    (void)backtrace(bt, 1);  // its first call loads libgcc (it allocates): not inside the handler, after a corruption
  }
  for (int sig : {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE}) signal(sig, on_fatal);
  Args args;
  if (const int rc = parse_args(argc, argv, args); rc >= 0) return rc;
  // --record describes one prompt and its generation: not a session.
  // Opened now, written after the generation: a run that ends early leaves it empty.
  FILE* record = nullptr;
  if (args.record_path.empty() && !args.record_label.empty()) { fprintf(stderr, "--record-label needs --record\n"); return 2; }
  if (!args.record_path.empty()) {
    if (args.interactive) { fprintf(stderr, "--record: not with -i\n"); return 2; }
    record = fopen(args.record_path.c_str(), "w");
    if (!record) { fprintf(stderr, "cannot write %s\n", args.record_path.c_str()); return 1; }
  }
  if (!args.trace_path.empty()) {  // written as the run ends: can it be? (an older trace there stays until then)
    FILE* f = fopen(args.trace_path.c_str(), "a");
    if (!f) { fprintf(stderr, "cannot write %s\n", args.trace_path.c_str()); return 1; }
    fclose(f);
  }
  const std::vector<std::string> sclk = record ? gpu_sclk() : std::vector<std::string>();  // as the run starts
  // storage reads per phase (record.h): the counter at the start, after the load, the prompt, the generation
  long long rd[4] = {record ? io_read_bytes() : -1, -1, -1, -1};

  // tokenizer only
  llama_log_set([](ggml_log_level, const char*, void*) {}, nullptr);
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.vocab_only = true;
  llama_model* tok_model = llama_model_load_from_file(args.model_path.c_str(), mp);
  if (!tok_model) { fprintf(stderr, "cannot load the tokenizer from %s\n", args.model_path.c_str()); return 1; }
  const llama_vocab* vocab = llama_model_get_vocab(tok_model);

  // A raw prompt (-p, -f) is the model's text as it is, special tokens written out where it has
  // them; with --chat or --think it is a user's text inside the template (turn_tokens).
  std::vector<int32_t> toks;
  if (!args.prompt.empty())  // -i without a prompt: the first turn is read after the load
    toks = args.mode == "raw" ? tokenize_text(vocab, kBos + args.prompt) : turn_tokens(vocab, args, args.prompt, true);
  // the default is the model's original training context (YaRN extends it 16x, to 1M: --max-ctx);
  // ~6.4 KB per position on the home die (compressed caches, index keys)
  if (!args.max_ctx_set) args.rt.max_ctx = 65536;

  if ((int)toks.size() >= args.rt.max_ctx) {
    fprintf(stderr, "prompt is %zu tokens; --max-ctx is %d\n", toks.size(), args.rt.max_ctx);
    return 1;
  }
  if ((int)toks.size() + args.n_predict > args.rt.max_ctx) {
    args.n_predict = args.rt.max_ctx - (int)toks.size();
    fprintf(stderr, "# generation capped at %d tokens by --max-ctx %d\n", args.n_predict, args.rt.max_ctx);
  }
  Model m;
  auto t0 = Clock::now();
  try {
    m.load(args.model_path);
  } catch (const std::exception& e) {
    fprintf(stderr, "load failed: %s\n", e.what());
    return 1;
  }
  {  // the experts that may run on the CPU: page tables now, not inside decode steps
    auto tm = Clock::now();
    const size_t n = m.map_experts(args.rt.n_threads);
    fprintf(stderr, "# mapped %.0f GB of CPU experts in %.1f s\n", n / 1e9, s_since(tm));
  }
  std::unique_ptr<Runtime> rt;
  RtOptions ro = args.rt;
  ro.prefill_load = args.prefill_load || env_has("DS_PREFILL_LOAD");
  // (the variable is for running the checks on this path, whose prompts are short: no least length then)
  if (args.prefill_load_min >= 0) ro.prefill_load_min = args.prefill_load_min;
  else if (!args.prefill_load) ro.prefill_load_min = 0;
  ro.prefill_skip_upper = !env_has("DS_PREFILL_ALL_LAYERS");  // (the variable: every layer runs every prompt token, as before step 347)
  ro.prefill_by_layer = ro.prefill_load || args.prefill_by_layer || env_has("DS_PREFILL_LAYERS");  // (the variable: for running the checks on this path)
  if (args.spec && args.rt.dspark.empty()) { fprintf(stderr, "--spec needs --dspark\n"); return 2; }
  rt.reset(new Runtime(m, ro, args.rt_path));
  rt->profile = args.profile;
  if (!args.trace_path.empty()) rt->set_trace(args.trace_path);
  if (!args.route_log.empty()) rt->log_routing(args.route_log);
  const double t_load = s_since(t0);
  if (record) rd[1] = io_read_bytes();
  fprintf(stderr, "# loaded in %.1f s; prompt %zu tokens; fake-quant on; %d threads\n", t_load, toks.size(), args.rt.n_threads);

  // One turn, or with -i a session: every turn's tokens are appended to the same context, as
  // encoding.py renders a chat: the reply's end of sequence, then <｜User｜>line<｜Assistant｜></think>.
  // So a turn's reply is what a fresh run on the whole conversation would print.
  // With --think the reference drops earlier turns' reasoning: a finished turn is rendered
  // <｜Assistant｜></think>answer. So each turn marks the context after its <｜Assistant｜>, and the
  // next one rewinds there and runs </think>, the answer's tokens, then its own (the answer runs
  // again: its states depended on the reasoning).
  const std::vector<int32_t> think_end_toks = tokenize_text(vocab, "</think>");
  if (think_end_toks.size() != 1) { fprintf(stderr, "</think> is not one token in this vocabulary\n"); return 1; }
  const int32_t think_end = think_end_toks[0];
  ThinkView view;
  view.mode = args.think_show;
  view.think_end = think_end;
  const int eos = llama_vocab_eos(vocab);
  Session sess{think_end, eos, args.n_predict, {}, {}};
  std::vector<int32_t>& pending = sess.pending;
  if (args.requests) {  // the empty context, to return to when a request cannot go on from what is kept
    signal(SIGUSR1, [](int) { g_cancel = 1; });
    rt->prefill_stop = [] { return g_cancel != 0; };
    rt->mark();
    view.mode = ThinkView::Ids;
    fprintf(stderr, "# ready for requests on stdin (docs/requests.md)\n");
    printf("ready\n");
    fflush(stdout);
  }
  TokenRecord tokens;
  tokens.on = args.token_record;
  if (!args.token_log.empty()) tokens.open(args.token_log);
  long n_requests = 0;
  size_t kept = 0;  // --requests: the prompt's first tokens that the context already held
  // --requests (README step 160): the tokens before the runtime's second saved point (empty:
  // there is none), and where this request puts it (0: nowhere)
  std::vector<int32_t> saved;
  size_t save_at = 0;
  for (bool first = true;; first = false) {
    if (args.requests) {
      RequestHead rq;
      std::string text;
      Spans spans;
      const Request got = read_request(vocab, args.rt.max_ctx, rt->tokens(), rq, toks, text, spans);
      if (got == Request::End) break;
      if (got == Request::Next) continue;
      const long n = rq.n, keep = rq.keep;
      const SamplerOptions& so = rq.sampler;
      g_cancel = 0;  // a signal that came after the last request ended was for that one
      first = n_requests++ == 0;  // (the logs are opened by the first request that runs)
      if (keep && rq.spans >= 0) keep_own_tokens(vocab, rt->tokens(), text, spans, args.rt.max_ctx, toks);
      const RequestStart st = start_request(rt.get(), vocab, toks, keep, saved);
      kept = st.kept;
      save_at = st.save_at;
      pending.clear();
      args.sampler = so;
      args.n_predict = (int)std::min<long>(n, args.rt.max_ctx - (long)toks.size());
      printf("prompt tokens=%zu n=%d kept=%zu ctx=%zu common=%zu how=%s\n", toks.size(), args.n_predict, kept, st.n_ctx, st.with_ctx, st.how);
      fflush(stdout);
    }
    if (args.interactive && (!first || toks.empty()) && !read_turn(rt.get(), args, vocab, sess, first, toks)) break;
    auto t1 = Clock::now();
    std::vector<float> logits;
    if (args.interactive && args.mode == "think") {  // the mark: after <｜Assistant｜>, before <think>
      rt->prefill(std::vector<int32_t>(toks.begin(), toks.end() - 1));
      rt->mark();
      logits = rt->prefill({toks.back()});
    } else {
      if (save_at) {  // (--requests) up to the shared start, the saved point, then the rest
        if (!rt->prefill(std::vector<int32_t>(toks.begin(), toks.begin() + save_at)).empty()) {  // (empty: cancelled)
          rt->mark(1);
          saved.assign(toks.begin(), toks.begin() + save_at);
          logits = rt->prefill(std::vector<int32_t>(toks.begin() + save_at, toks.end()));
        }
      } else {
        logits = rt->prefill(kept ? std::vector<int32_t>(toks.begin() + kept, toks.end()) : toks);
      }
    }
    const double t_pp = s_since(t1);
    if (record) rd[2] = io_read_bytes();
    auto t2 = Clock::now();
    Turn turn;
    turn.view = &view;
    turn.rec = &tokens;
    tokens.begin(toks.size(), kept, fnv1a64_ids(toks), args.sampler, args.n_predict);
    view.begin(args.mode == "think");
    if (logits.empty()) turn.cancelled = true;  // --requests: the prompt was stopped between its chunks
    else if (args.spec) generate_spec(rt.get(), args, vocab, eos, logits, first, pending, turn);
    else generate_plain(rt.get(), args, vocab, eos, logits, rt->n_past(), pending, turn);
    const double t_tg = s_since(t2);
    if (record) rd[3] = io_read_bytes();
    report_turn(*rt, args.requests, view, turn, eos, TurnStats{toks.size(), kept, saved.size(), t_pp, t_tg});
    if (record) {
      const RecordRun r{toks, sclk, rd, t_load, t_pp, t_tg, turn.n_gen, turn.gen, turn.spec_steps, turn.spec_plain, turn.spec_accepted, turn.spec_hist, turn.draft_ms, turn.verify_ms};
      const Runtime* rtp = rt.get();
      if (!write_record(record, args, ro, r, rtp)) { fprintf(stderr, "cannot write %s\n", args.record_path.c_str()); return 1; }
      record = nullptr;
    }
    if (!args.interactive && !args.requests) break;
    {  // --think: what the next turn keeps of this reply
      auto it = std::find(turn.gen.begin(), turn.gen.end(), think_end);
      sess.answer.assign(it == turn.gen.end() ? it : it + 1, turn.gen.end());
      if (!sess.answer.empty() && sess.answer.back() == eos) sess.answer.pop_back();
    }
  }
  fatal_phase("main: freeing the tokenizer");
  llama_model_free(tok_model);
  llama_backend_free();
  rt.reset();  // here, not among main's locals, so the phases around it are exact
  fatal_phase("main: its locals (the model's unmap)");
  return 0;
}

// Errors after startup (a chunk past --max-ctx, a rewind without a mark)
// end the run with their message; unwinding closes the runtime, so a --trace is still written.
int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    fprintf(stderr, "\nerror: %s\n", e.what());
    return 1;
  }
}
