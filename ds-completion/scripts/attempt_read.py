#!/usr/bin/env python3
"""The path of an attempt (scripts/attempt.sh), from pi's events: every turn's reasoning and
text in short, every tool call with what came back, and at the end what was read, searched and
changed. For reading where the model went, not for scoring it.

    scripts/attempt_read.py data/attempts/<attempt> [--full]     --full: no text is cut
"""
import json
import os
import sys


def cut(s, n, full):
    s = ' '.join(str(s).split())
    return s if full or len(s) <= n else s[:n] + ' ...[%d more]' % (len(s) - n)


def main():
    a = [x for x in sys.argv[1:] if x != '--full']
    full = '--full' in sys.argv
    if len(a) != 1:
        sys.exit(__doc__)
    path = a[0] if a[0].endswith('.jsonl') else os.path.join(a[0], 'events.jsonl')
    ev = [json.loads(l) for l in open(path, encoding='utf-8') if l.strip()]
    msgs = [e['message'] for e in ev if e['type'] == 'message_end']
    t0 = next((m['timestamp'] for m in msgs if m.get('timestamp')), 0)
    results = {m['toolCallId']: m for m in msgs if m['role'] == 'toolResult'}
    errors = {e['toolCallId']: e.get('isError') for e in ev if e['type'] == 'tool_execution_end'}
    turn, tin, tout, reads, edits, cmds, failed = 0, 0, 0, [], [], 0, 0
    for m in msgs:
        if m['role'] == 'user':
            print('TASK  ' + cut(''.join(c.get('text', '') for c in m['content']), 600, full))
        if m['role'] != 'assistant':
            continue
        turn += 1
        u = m.get('usage', {})
        tin += u.get('input', 0) + u.get('cacheRead', 0)
        tout += u.get('output', 0)
        print('\n#%d  %4.0f s  prompt %d (%d new), reply %d tokens%s' % (
            turn, (m.get('timestamp', t0) - t0) / 1000, u.get('input', 0) + u.get('cacheRead', 0), u.get('input', 0),
            u.get('output', 0), '' if m.get('stopReason') in ('toolUse', 'stop') else '  [%s]' % m.get('stopReason')))
        for c in m['content']:
            if c['type'] == 'thinking':
                print('  thinks: ' + cut(c.get('thinking', ''), 500, full))
            elif c['type'] == 'text' and c['text'].strip():
                print('  says:   ' + cut(c['text'], 800, full))
            elif c['type'] == 'toolCall':
                arg = c['arguments']
                name = c['name']
                what = arg.get('command') or arg.get('path') or arg.get('file_path') or json.dumps(arg, ensure_ascii=False)
                extra = ''
                if name == 'read':
                    reads.append(what)
                    extra = ''.join(' %s=%s' % (k, arg[k]) for k in ('offset', 'limit') if k in arg)
                elif name in ('edit', 'write'):
                    edits.append(what)
                else:
                    cmds += 1
                r = results.get(c['id'], {})
                text = ''.join(x.get('text', '') for x in r.get('content', []))
                bad = errors.get(c['id'])
                failed += bool(bad)
                print('  %-5s   %s%s' % (name, cut(what, 400, full), extra))
                print('          -> %s%d chars: %s' % ('ERROR, ' if bad else '', len(text), cut(text, 300, full)))
    print('\n%d turns, %.0f s; prompt tokens sent %d in all, reply tokens %d' % (
        turn, (msgs[-1].get('timestamp', t0) - t0) / 1000 if msgs else 0, tin, tout))
    print('%d shell commands, %d reads, %d edits or writes; %d tool calls failed' % (cmds, len(reads), len(edits), failed))
    for title, xs in (('read', reads), ('changed', edits)):
        seen = []
        for x in xs:
            if x not in seen:
                seen.append(x)
        print('%s, in order: %s' % (title, ', '.join('%s%s' % (x, ' x%d' % xs.count(x) if xs.count(x) > 1 else '') for x in seen) or 'nothing'))


if __name__ == '__main__':
    main()
