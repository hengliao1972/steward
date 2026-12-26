"""Offline smoke checks. No live requests, accelerator allocation or model imports."""
import ast
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import preflight as pre


def check():
    for name, entry in pre.manifest['sam_wrapper'].items():
        assert pre.sha256(HERE/'steward_npu'/name) == entry['sha256'], name
    for p in HERE.rglob('*.py'):
        compile(p.read_bytes(), str(p), 'exec')
    for p in HERE.glob('*.sh'):
        subprocess.run(['bash', '-n', str(p)], check=True)
    for patchfile in HERE.glob('dependencies/*.patch'):
        subprocess.run(['git', 'apply', '--stat', str(patchfile)], cwd=HERE, check=True, stdout=subprocess.PIPE)
    for source in HERE.glob('requirements-*.txt'):
        for line in source.read_text().splitlines():
            if '==' in line:
                pkg, version = line.split('==')
                assert pre.manifest['packages'][pkg] == version
    original = HERE.parents[1]/'server.py'
    if original.exists():
        assert pre.sha256(original) == pre.manifest['deployment']['server.py']['sha256']
    tree = ast.parse((HERE/'foundation.py').read_text())
    routes = {d.args[0].value for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
              for d in n.decorator_list if isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute)
              and d.func.attr in ('get', 'post')}
    assert routes == {'/api/classify', '/api/depth_pointcloud', '/api/hunyuan3d_generate', '/health'}
    sam = (HERE/'steward_npu/perception/sam3_api_srv.py').read_text()
    assert '"/api/segment"' in sam and '"/api/health"' in sam
    data = [{'status': 'ready', 'workers': 1}, {'ok': True, 'models_present': {
        'depth_anything_v2': True, 'siglip_so400m': True, 'hunyuan3d_2_1': True}}]
    with patch.dict(os.environ, {}, clear=True), patch.object(pre, 'health', side_effect=data) as fake:
        with contextlib.redirect_stdout(io.StringIO()):
            pre.existing()
        assert [x.args for x in fake.call_args_list] == [('18461', '/api/health'), ('7450', '/health')]
    resident = {'ok': True, 'models_present': dict.fromkeys(data[1]['models_present'], False),
                'loaded': {'depth': True, 'siglip': True, 'hunyuan3d': True}}
    with patch.object(pre, 'health', side_effect=[data[0], resident]), contextlib.redirect_stdout(io.StringIO()) as log:
        pre.existing()
        assert 'Keep the service running' in log.getvalue()
    resident['loaded']['siglip'] = False
    with patch.object(pre, 'health', side_effect=[data[0], resident]), contextlib.redirect_stdout(io.StringIO()):
        try:
            pre.existing()
        except SystemExit as exc:
            assert "neither loaded nor configured: ['siglip']" in str(exc)
        else:
            raise AssertionError('missing model accepted')
    with patch.object(pre, 'health', side_effect=[{}, {}]):
        try:
            pre.existing()
        except SystemExit as e:
            assert 'sam3' in str(e) and 'foundation' in str(e)
        else:
            raise AssertionError('invalid service accepted')
    print('Offline smoke checks passed. No live endpoint or inference tested.')


if __name__ == '__main__':
    check()
