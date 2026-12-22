#!/usr/bin/env bash
# Wave-6 corpus growth: PyPI SDISTS (direct JSON API, no pip build
# hooks), no overlap with GitHub waves 1-5. pypi.org and
# files.pythonhosted.org are allowlisted hosts. Wheels yield ~36 MB
# for 70 popular libs because they strip tests — sdists carry the full
# source tree including test suites (2-5x). Additive; MERGE=1 at a
# wave boundary only.
#
# WHY: Codex scaling curve (batch-16: 2.00% HumanEval @ 159 GB) says
# data volume binds before mechanism. GitHub waves add ~250 MB each;
# a long tail of sdists adds comparable volume from a different
# distribution (application + test code, not just library source).
#
# Curated list: popular, TEST/BENCH-FREE packages only. Never add
# human-eval, evalplus, lm-evaluation-harness, bigcode eval tooling,
# or anything shipping benchmark data (contamination grep gate runs on
# this tree before any wave dispatch).
set -euo pipefail
trap 'rc=$?; echo "::error title=fetch_code_corpus_pypi failed::line ${LINENO}: ${BASH_COMMAND} (exit ${rc})"; exit $rc' ERR
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
OUT="$ROOT/work/deps/codecorpus_extra6"
MERGE="${MERGE:-0}"
mkdir -p "$OUT"
cd "$OUT"

PKGS="
click rich pydantic httpx anyio certifi charset-normalizer idna
soupsieve beautifulsoup4 python-dateutil pytz six markdown markupsafe
jinja2 itsdangerous werkzeug typing-extensions packaging pluggy
iniconfig exceptiongroup tomli platformdirs filelock regex tqdm
joblib threadpoolctl pyyaml toml tomlkit flake8 mccabe pycodestyle
pyflakes isort gast opt-einsum wrapt protobuf jsonschema attrs cattrs
semantic-version distlib pip setuptools wheel build urllib3 requests
oauthlib pyjwt paramiko sqlparse alembic python-dotenv zipp fasteners
monotonic pygments tabulate humanize python-slugify Unidecode wcwidth
starlette uvicorn aiohttp multidict yarl frozenlist aiohappyhttpb2
blinker peewee pendulum croniter dateparser langcodes dnspython
pymongo redis kafka-python pika sqlalchemy alembic marshmallow
cerberus schematics jsonlines orjson ujson simplejson msgpack
cbor2 zstandard lz4 brotli mmh3 xxhash base58 coincurve ecdsa
pynacl bcrypt passlib argon2-cffi secretstorage keyring
matplotlib seaborn plotly bokeh altair streamlit folium ipyleaflet
scikit-learn statsmodels sympy numba llvmlite networkx
pandas polars pyarrow tables numexpr blosc zarr xarray dask
distributed intake openpyxl xlsxwriter xlrd xlwt pyexcel
pillow imageio opencv-python-headless scikit-image imread
nltk spacy textblob word2vec gensim
flask django celery kombu kombu rancher
pytest nose2 behave lettuce pyhamcrest hypothesis
mypy pyright autopep8 rope bibtexparser pdoc mkdocs
sphinx docutils mkdocstrings
typer fire rich-click command
boto3 botocore aiobotocore azure-storage-blob google-cloud-storage
docker kubernetes openshift fabric invoke doit
pwntools paramiko-plus scapy dpkt pcapy
biopython pysam scikit-bio pyteomics
rdkit openbabel pymol
"
PKGS=$(echo $PKGS | tr -s ' \n' ' ')

for p in $PKGS; do
  # skip if already extracted (idempotent re-runs)
  compgen -G "${p}-*" > /dev/null && continue
  url=$(curl -sfL "https://pypi.org/pypi/$p/json" \
        | python3 -c "import json,sys
d=json.load(sys.stdin)
u=d['urls']
sd=[x for x in u if x['packagetype']=='sdist']
print(sd[0]['url'] if sd else '')" 2>/dev/null || true)
  [ -n "$url" ] || { echo "skip $p (no sdist)"; continue; }
  f=$(basename "$url")
  if curl -sfL "$url" -o "$f"; then
    case "$f" in
      *.tar.gz|*.tgz)
        d="${f%.tar.gz}"; d="${d%.tgz}"
        mkdir -p "$d"
        tar xzf "$f" -C "$d" --strip-components=1
        ;;
      *.zip)
        d="${f%.zip}"
        mkdir -p "$d"
        unzip -qo "$f" -d "$d"
        ;;
      *) echo "skip $p (unknown archive $f)"; rm -f "$f"; continue ;;
    esac
    rm -f "$f"
    echo "ok $p"
  else
    echo "skip $p (download failed)"
  fi
done

N=$(find . -name '*.py' | wc -l)
B=$(find . -name '*.py' -print0 | xargs -0 cat 2>/dev/null | wc -c)
echo "pypi extra (sdists): $N python files, $B bytes"
if [ "$MERGE" = "1" ]; then
  cp -r "$OUT"/. "$ROOT/work/deps/codecorpus/"
  echo "merged into work/deps/codecorpus"
fi
