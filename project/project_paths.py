"""Repository locations shared by the three robot projects."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOMAINS = ("dual_arm", "shelf", "firefighting")


def domain_paths(package):
    return [str(path) for domain in DOMAINS if (path := ROOT / domain / package).is_dir()]


def source_files(*packages):
    """List source files with their repository paths, omitting legacy symlinks."""
    for package in packages:
        for folder in (ROOT / package, *map(Path, domain_paths(package))):
            yield from (path for path in sorted(folder.glob("*.py")) if not path.is_symlink())
