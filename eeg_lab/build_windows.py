"""Build the Windows x64 app with PyInstaller.

On Windows, run: py -3.12 build_windows.py --install-dependencies
"""

import argparse
import os
import platform
import struct
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEPENDENCIES = (
    'numpy==1.26.4', 'scipy==1.13.1', 'scikit-learn==1.4.2', 'matplotlib==3.8.4',
    'brainflow==5.24.0', 'pylsl==1.18.2', 'ffpyplayer==4.5.4', 'pyinstaller==6.22.3',
    'PySide6-Essentials==6.10.2', 'pyqtgraph==0.13.7', 'opencv-python-headless==4.11.0.86',
    'PySide6-Addons==6.10.2', 'imageio-ffmpeg==0.6.0',
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install-dependencies', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT / 'dist')
    parser.add_argument('--work', type=Path, default=ROOT / 'build' / 'windows')
    args = parser.parse_args()
    if (platform.system() != 'Windows' or struct.calcsize('P') != 8
            or platform.machine().lower() not in ('amd64', 'x86_64') or sys.version_info[:2] != (3, 12)):
        parser.error('Use an x64 Windows Python 3.12 interpreter.')
    if args.install_dependencies:
        subprocess.run([sys.executable, '-m', 'pip', 'install', *DEPENDENCIES], check=True)

    import ffpyplayer
    from PyInstaller.__main__ import run

    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    options = [
        '--noconfirm', '--noupx', '--onefile', '--windowed', '--name', 'EEGDecoder-win-x64',
        '--paths', str(ROOT.parent), '--exclude-module', 'tkinter',
        '--distpath', str(args.output.resolve()), '--workpath', str(work), '--specpath', str(work),
        '--copy-metadata', 'brainflow', '--copy-metadata', 'ffpyplayer',
        '--copy-metadata', 'pylsl', '--collect-binaries', 'pylsl',
        '--copy-metadata', 'PySide6-Essentials', '--copy-metadata', 'shiboken6',
        '--copy-metadata', 'pyqtgraph',
        '--copy-metadata', 'PySide6-Addons', '--collect-data', 'imageio_ffmpeg',
        '--collect-submodules', 'ffpyplayer',
    ]

    def bundle(option, path, destination):
        if not path.is_file():
            raise FileNotFoundError(path)
        options.extend((option, f'{path}:{destination}'))

    board_lib = Path(find_spec('brainflow').origin).parent / 'lib'
    for name in ('BoardController.dll', 'Unicorn.dll'):
        bundle('--add-binary', board_lib / name, 'brainflow/lib')
    bundle('--add-data', ROOT / 'licenses' / 'Unicorn.txt', 'licenses')
    bundle('--add-data', ROOT / 'assets' / 'voice_ko.npz', 'eeg_lab/assets')
    bundle('--add-data', ROOT / 'assets' / 'voice_options_en.npz', 'eeg_lab/assets')

    for location in map(Path, ffpyplayer.dep_bins):
        folder = location.parent.name
        target = f'share/ffpyplayer/{folder}/bin'
        for binary in location.glob('*.dll'):
            bundle('--add-binary', binary, target)
        for notice in location.glob('COPYING*'):
            bundle('--add-data', notice, target)
        readme = location.parent / 'README.txt'
        if readme.is_file():
            bundle('--add-data', readme, f'share/ffpyplayer/{folder}')
    if not ffpyplayer.dep_bins:
        parser.error('The Windows FFPyPlayer wheel must supply FFmpeg and SDL binaries.')

    system_dir = Path(os.environ['SystemRoot']) / 'System32'
    for name in ('msvcp140.dll', 'vcomp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll'):
        runtime = system_dir / name
        if runtime.is_file():
            bundle('--add-binary', runtime, '.')

    run([*options, str(ROOT.parent / 'app' / '__main__.py')])


if __name__ == '__main__':
    main()
