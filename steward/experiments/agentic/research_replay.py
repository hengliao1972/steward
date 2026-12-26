"""Replay an Explorer program on the public projection of its recorded sensor inputs."""

from pathlib import Path
from research_diagnostic import diagnose

# The diagnostic runs in its own container. Only the broker executes Explorer code,
# in a second sandbox that sees the selected NPZs but never the reference result.
_DRIVER = r"""
from pathlib import Path
import hashlib
import json
import math
import tempfile
import numpy as np
from research_cells import install_client
install_client('/cells.sock')
from steward.ego.python_worker import run_code


def compare(expected, observed):
    # Treat JSON booleans as distinct from numbers, and expose even small drift.
    summary = dict(status='match', numbers=0, max_abs_error=None)
    todo = [('$', expected, observed)]
    while todo:
        path, a, b = todo.pop()
        if type(a) in (int, float) and type(b) in (int, float):
            summary['numbers'] += 1
            try:
                error = abs(a - b)
                if math.isfinite(error):
                    summary['max_abs_error'] = max(summary['max_abs_error'] or 0, error)
                else:
                    summary['overflow'] = True
            except OverflowError:
                summary['overflow'] = True
            if a == b:
                continue
        elif type(a) is type(b):
            if isinstance(a, dict) and a.keys() == b.keys():
                todo.extend(((path + '.' + k)[:160], a[k], b[k]) for k in a)
                continue
            if isinstance(a, list) and len(a) == len(b):
                todo.extend((f'{path}[{i}]'[:160], x, y) for i, (x, y) in enumerate(zip(a, b)))
                continue
            if not isinstance(a, (list, dict)) and a == b:
                continue
        summary['status'] = 'mismatch'
        summary.setdefault('difference_at', path)
    if summary.get('overflow'):
        summary['max_abs_error'] = None
    return summary


def main():
    root = next(Path('evidence').iterdir())
    cells = json.loads((root / 'index.json').read_bytes())['cells']
    program = root / 'frames' / str(PROGRAM_CELL)
    packet = root / 'frames' / str(PACKET_CELL)
    record = cells[PROGRAM_CELL - 1]
    sample = cells[PACKET_CELL - 1]
    mode = 'probe' if CUSTOM else 'original' if PROGRAM_CELL == PACKET_CELL else 'counterfactual'
    coverage = dict(expected=[], missing=[], fields={}, robot_json={}, notes=sample.get('notes', []))
    reply = dict(mode=mode, program_cell=None if CUSTOM else PROGRAM_CELL, packet_cell=PACKET_CELL,
                 cell_ok=False, error=[], program_sha256=None, worker_image_match=None,
                 input_coverage=coverage, input_fields=[], result=None,
                 comparison=dict(status='cell_failed' if mode == 'original' else 'not_applicable'))
    if mode == 'original':
        reply['original_cell_ok'] = record.get('ok')
        reply['original_exception'] = record.get('exception')
    if sample.get('tool_seq') is not None:
        tools = json.loads((root / 'tool_clocks.json').read_bytes())
        reply['packet_tool'] = tools[sample['tool_seq'] - 1]
    try:
        # Older exports have only observation.inputs. Never borrow f0 from another
        # cell to fill a missing slot, even if its frame number appears to match.
        names = sample.get('packet_files')
        coverage['layout'] = 'packet_files' if names is not None else 'legacy'
        if names is None:
            names = [f'f{i}.npz' for i in range(len(sample.get('inputs') or [None]))]
        if not names or names != [f'f{i}.npz' for i in range(len(names))] or len(names) > 5:
            raise ValueError('invalid packet file list')
        coverage['expected'] = names
        for name in names:
            if not (packet / name).is_file():
                coverage['missing'].append(name)
                continue
            with np.load(packet / name, allow_pickle=False) as frame:
                coverage['fields'][name] = sorted(frame.files)
            meta = sample.get('packets', {}).get(name, {})
            coverage['robot_json'][name] = meta.get('robot_json', 'unknown')
        reply['input_fields'] = coverage['fields'].get('f0.npz', [])
        if not CUSTOM and not (program / 'program.py').is_file():
            raise ValueError('archived program unavailable')
        raw = CUSTOM.encode() if CUSTOM else (program / 'program.py').read_bytes()
        digest = reply['program_sha256'] = hashlib.sha256(raw).hexdigest()
        if not CUSTOM and record.get('program_sha256', digest) != digest:
            raise ValueError('program digest mismatch')
        if coverage['missing']:
            raise ValueError('missing archived inputs: ' + ', '.join(coverage['missing']))
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / 'cell'
            try:
                result = run_code(raw.decode('utf8'), packet, case, names=names)
                view = case / 'view.png'
                if view.is_file():
                    # The ordinary diagnostic path bounds and re-encodes the preview.
                    Path('/tmp/diagnostic.png').write_bytes(view.read_bytes())
                    if mode == 'original' and (program / 'view.png').is_file():
                        from PIL import Image
                        with Image.open(view) as new, Image.open(program / 'view.png') as old:
                            reply['view_pixels_match'] = np.array_equal(
                                np.asarray(new.convert('RGB')), np.asarray(old.convert('RGB')))
            finally:
                manifest = case / 'manifest.json'
                if manifest.is_file() and not CUSTOM and record.get('worker_image'):
                    image = json.loads(manifest.read_bytes()).get('image')
                    reply['worker_image_match'] = image == record['worker_image']
        reply.update(cell_ok=True, result=result)
    except (ValueError, RuntimeError, OSError) as exc:
        reply['error'] = str(exc)[:2400].splitlines()[-3:]
        if mode == 'original' and reply['original_exception'] and reply['error']:
            reply['exception_match'] = reply['error'][-1].strip() == reply['original_exception']
        return reply
    if mode == 'original':
        reference = program / 'result.json'
        if not reference.is_file():
            reply['comparison'] = dict(status='missing_result')
        else:
            reply['comparison'] = compare(json.loads(reference.read_bytes()), result)
    return reply


reply = main()
text = json.dumps(reply, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
if len(text.encode()) >= 32768:
    # Preserve a parseable comparison even when the cell exceeds the diagnostic preview.
    reply.update(result=None, result_omitted='diagnostic output limit')
    text = json.dumps(reply, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
print(text)
"""


def replay(root: Path, source: Path, q: dict):
    frames = q.get("frames")
    if (
        not q.get("tag")
        or type(frames) is not list
        or len(frames) not in (1, 2)
        or not all(type(n) is int and n > 0 for n in frames)
    ):
        raise ValueError("Choose [program_cell] or [program_cell, packet_cell]")
    custom = q.get("probe", "")
    if type(custom) is not str or len(custom.encode()) > 16000 or (custom and len(frames) != 1):
        raise ValueError("Use one packet and at most 16KB for a counterexample cell")
    code = f"PROGRAM_CELL={frames[0]}\nPACKET_CELL={frames[-1]}\nCUSTOM={custom!r}\n" + _DRIVER
    return diagnose(
        root,
        source,
        dict(tag=q["tag"], frames=list(dict.fromkeys(frames)), robot=q.get("robot", {}), program=code),
        replay=True,
    )
