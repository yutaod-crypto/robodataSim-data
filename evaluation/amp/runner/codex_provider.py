"""Isolated login transport; credentials remain local and never enter policy kernel."""
import os,shutil
from pathlib import Path
from run_policy import MODEL

def isolated_command(directory, images, effort='medium'):
    if not shutil.which('bwrap'): raise RuntimeError('bubblewrap is required; no unisolated fallback')
    home = Path.home()
    CODEX = Path(os.environ.get('HORIZON_CODEX_BIN') or shutil.which('codex') or '')
    if not CODEX.is_file(): raise RuntimeError('Set HORIZON_CODEX_BIN to your Codex executable')
    auth = home/'.codex/auth.json'
    if not auth.is_file(): raise RuntimeError('Run codex login first')
    command = ['bwrap', '--unshare-all', '--share-net', '--die-with-parent', '--new-session']
    for path in ['/usr', '/lib', '/lib64']:
        if Path(path).exists(): command += ['--ro-bind', path, path]
    for path in ['/etc/resolv.conf', '/etc/hosts', '/etc/nsswitch.conf', '/etc/ssl/certs']:
        if Path(path).exists(): command += ['--ro-bind', path, path]
    command += ['--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
                '--dir', str(home/'.codex'), '--ro-bind', str(auth), str(auth),
                '--ro-bind', str(CODEX), '/opt/codex',
                '--ro-bind', str(directory), '/input', '--chdir', '/tmp',
                '/opt/codex', 'exec', '--ignore-user-config', '--ephemeral',
                '--skip-git-repo-check', '--sandbox', 'read-only', '--model', MODEL,
                '-c', 'features.shell_tool=false', '-c', 'features.apps=false',
                '-c', 'features.plugins=false', '-c', 'features.multi_agent=false',
                '-c', 'features.code_mode=false', '-c', 'features.code_mode_host=false',
                '-c', 'features.sleep_tool=false', '-c', 'features.tool_suggest=false',
                '-c', 'web_search="disabled"', '-c', 'skills.bundled.enabled=false',
                '-c', 'skills.include_instructions=false', '-c', 'project_doc_max_bytes=0',
                '-c', 'model_instructions_file="/input/instructions.txt"',
                '-c', f'model_reasoning_effort="{effort}"', '--json']
    for name in images: command += ['--image', '/input/'+name]
    return command + ['-']
