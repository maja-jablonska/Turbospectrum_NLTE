#!/bin/bash

# Script to download default files for Turbospectrum
# Based on the information in DOC/Turbospectrum_v20_Documentation_v6.pdf

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)
PROJECT_ROOT=$(cd "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)

# Function to display usage instructions
usage() {
    echo "Usage: $0 [options]"
    echo "Downloads default files for Turbospectrum."
    echo ""
    echo "Options:"
    echo "  --atmospheres <type>   Download model atmospheres. <type> can be 'MARCS', 'STAGGER', or 'all'."
    echo "  --nlte-atoms <El...>   Download whole 1D MARCS NLTE grids + model atoms for these elements"
    echo "                         (e.g. 'Fe Mg'; 'all' for every element). 2-27 GB per element, kept zipped."
    echo "                         For a grid of spectra, scripts/fetch_nlte_departures.py is usually enough."
    echo "  --linelists            Download the recommended line lists."
    echo "  --gold-sample          Download the gold sample dataset (configurable via GOLD_SAMPLE_URL/GOLD_SAMPLE_PATH)."
    echo "  --output-dir <path>    Base directory for all downloaded files (default: <project>/input_files)."
    echo "  --force                Re-download files even if a previous run completed successfully."
    echo "  --all                  Download atmospheres and line lists (not NLTE grids)."
    echo "  -h, --help             Display this help message."
}

# --- Configuration ---

# Source environment variables to get destination paths
if [ -f "${SCRIPT_DIR}/env.sh" ]; then
    source "${SCRIPT_DIR}/env.sh"
else
    echo "Error: env.sh not found in the scripts directory."
    exit 1
fi

# Keeper / Seafile shared-link identifiers.
# The "files/?p=" URL serves HTML; append "&dl=1" for direct download.
# The API endpoint lists directory contents as JSON.
SHARE_TOKEN="6eaecbf95b88448f98a4"
KEEPER_DL="https://keeper.mpdl.mpg.de/d/${SHARE_TOKEN}/files/"
KEEPER_API="https://keeper.mpdl.mpg.de/api/v2.1/share-links/${SHARE_TOKEN}/dirents/"
# Legacy alias kept for any external references.
BASE_URL="${KEEPER_DL}?p="

# Define paths for NLTE data, as they are not in env.sh
NLTE_BASE_PATH="${NLTE_BASE_PATH:-${PROJECT_ROOT}/input_files/nlte_data}"
NLTE_ATOM_PATH="${NLTE_ATOM_PATH:-$NLTE_BASE_PATH/model_atoms}"
NLTE_GRID_PATH="${NLTE_GRID_PATH:-$NLTE_BASE_PATH/departure_grids}"

# Allow overriding STAGGER path
STAGGER_PATH="${STAGGER_PATH:-${PROJECT_ROOT}/input_files/model_atmospheres/STAGGER_grid}"

# Optional gold sample download location (override via env)
GOLD_SAMPLE_URL="${GOLD_SAMPLE_URL:-${BASE_URL}/gold_sample/}"
GOLD_SAMPLE_PATH="${GOLD_SAMPLE_PATH:-${PROJECT_ROOT}/gold_sample}"

# Whether to force re-download even if a previous run completed
FORCE_DOWNLOAD=false

# --- Pre-scan for --output-dir (must apply before any download runs) ---

_prev_arg=""
for _arg in "$@"; do
    if [[ "$_prev_arg" == "--output-dir" ]]; then
        OUTPUT_DIR="$_arg"
        break
    fi
    _prev_arg="$_arg"
done
unset _prev_arg _arg

if [[ -n "${OUTPUT_DIR:-}" ]]; then
    mkdir -p "$OUTPUT_DIR"
    OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
    MODEL_PATH="${OUTPUT_DIR}/model_atmospheres/1D/marcs_standard_comp"
    STAGGER_PATH="${OUTPUT_DIR}/model_atmospheres/STAGGER_grid"
    NLTE_BASE_PATH="${OUTPUT_DIR}/nlte_data"
    NLTE_ATOM_PATH="${NLTE_BASE_PATH}/model_atoms"
    NLTE_GRID_PATH="${NLTE_BASE_PATH}/departure_grids"
    LINELIST_PATH="${OUTPUT_DIR}/linelists"
    GOLD_SAMPLE_PATH="${OUTPUT_DIR}/gold_sample"
    TMP_PATH="${OUTPUT_DIR}/.tmp"
    mkdir -p "$TMP_PATH"
    echo "Output directory: $OUTPUT_DIR"
fi

# --- Helpers ---

should_skip_download() {
    local target_dir="$1"
    local label="$2"
    local marker="$target_dir/.download_complete"

    if [ -f "$marker" ] && [ "$FORCE_DOWNLOAD" = false ]; then
        echo "$label already downloaded at $target_dir. Skipping (use --force to re-download)."
        return 0
    fi
    return 1
}

mark_download_complete() {
    local target_dir="$1"
    mkdir -p "$target_dir"
    touch "$target_dir/.download_complete"
}

# Download a directory tree from the Keeper Seafile share via its REST API.
# Handles recursive subdirectories. Skips files that already exist locally.
#
# Usage: download_keeper_dir <remote_path> <target_dir> <label> [accept_glob] [_depth]
#   remote_path  — path on the share, e.g. /linelist/
#   target_dir   — local destination
#   label        — human-readable label for progress messages
#   accept_glob  — optional comma-separated fnmatch patterns (e.g. "atom.*")
#   _depth       — internal recursion counter (do not set manually)
download_keeper_dir() {
    local remote_path="$1"
    local target_dir="$2"
    local label="$3"
    local accept="${4:-}"
    local _depth="${5:-0}"

    if [ "$_depth" -eq 0 ]; then
        if should_skip_download "$target_dir" "$label"; then
            return 0
        fi
        echo "Downloading $label from Keeper share..."
    fi

    mkdir -p "$target_dir"

    local listing
    listing=$(curl -sL "${KEEPER_API}?path=${remote_path}" 2>/dev/null)

    if [ -z "$listing" ] || ! python3 -c "import json,sys; json.load(sys.stdin)" <<< "$listing" >/dev/null 2>&1; then
        echo "Error: could not list ${remote_path} on Keeper share."
        return 1
    fi

    # Emit tab-separated entries: "F\tpath\tname" for files, "D\tpath\tname" for dirs.
    local entries
    entries=$(python3 -c "
import json, sys, fnmatch
data = json.loads(sys.stdin.read())
accept = '''${accept}'''
for item in data.get('dirent_list', []):
    if item.get('is_dir'):
        print('D\t' + item['folder_path'] + '\t' + item['folder_name'])
    else:
        name = item['file_name']
        if accept and not any(fnmatch.fnmatch(name, p.strip()) for p in accept.split(',')):
            continue
        print('F\t' + item['file_path'] + '\t' + name)
" <<< "$listing" 2>/dev/null)

    local failed=0
    while IFS=$'\t' read -r kind path name; do
        [ -z "$kind" ] && continue
        if [ "$kind" = "D" ]; then
            download_keeper_dir "$path" "$target_dir/$name" "$label" "$accept" $((_depth + 1)) || failed=$((failed + 1))
        elif [ "$kind" = "F" ]; then
            local dest="$target_dir/$name"
            if [ -f "$dest" ] && [ "$FORCE_DOWNLOAD" = false ]; then
                continue
            fi
            echo "  $name"
            if ! wget -q --show-progress --continue -O "$dest" "${KEEPER_DL}?p=${path}&dl=1"; then
                echo "  Warning: failed to download $name"
                rm -f "$dest"
                failed=$((failed + 1))
            fi
        fi
    done <<< "$entries"

    if [ "$_depth" -eq 0 ]; then
        if [ "$failed" -eq 0 ]; then
            mark_download_complete "$target_dir"
            echo "$label download complete."
        else
            echo "Warning: $label had $failed failure(s). Re-run to retry."
        fi
    fi
    return "$failed"
}


# --- Download Functions ---

# Download MARCS model atmospheres
download_marcs() {
    local target_dir="$MODEL_PATH"
    # The &dl=1 parameter triggers a direct download (302 → seafhttp blob)
    # instead of the HTML file-browser page.
    local zip_url="https://keeper.mpdl.mpg.de/d/6eaecbf95b88448f98a4/files/?p=/atmospheres/marcs_standard_comp.zip&dl=1"
    local zip_file="$TMP_PATH/marcs_standard_comp.zip"
    local max_retries=3

    if should_skip_download "$target_dir" "MARCS atmospheres"; then
        return 0
    fi

    mkdir -p "$target_dir"
    mkdir -p "$TMP_PATH"

    if [ ! -f "$zip_file" ]; then
        echo "Downloading MARCS atmospheres (~135 MB)..."
        local attempt
        for attempt in $(seq 1 "$max_retries"); do
            if wget -q --show-progress \
                    --continue \
                    --content-disposition \
                    -O "$zip_file" \
                    "$zip_url"; then
                break
            fi
            echo "Warning: MARCS download attempt $attempt/$max_retries failed."
            if [ "$attempt" -eq "$max_retries" ]; then
                echo "Error: could not download MARCS ZIP after $max_retries attempts."
                echo "You can download manually from:"
                echo "  $zip_url"
                echo "Save to: $zip_file"
                echo "Then re-run this script."
                rm -f "$zip_file"
                return 1
            fi
            sleep $(( attempt * 5 ))
        done
    fi

    # Verify the ZIP is not truncated (content-length is ~141 MB).
    local min_size=100000000  # 100 MB sanity floor
    local actual_size
    actual_size="$(wc -c < "$zip_file" 2>/dev/null || echo 0)"
    if [ "$actual_size" -lt "$min_size" ]; then
        echo "Error: MARCS ZIP looks truncated (${actual_size} bytes < ${min_size})."
        echo "Deleting and re-run to retry."
        rm -f "$zip_file"
        return 1
    fi

    echo "Unzipping models to $target_dir..."
    if ! unzip -o "$zip_file" -d "$target_dir"; then
        echo "Error: Failed to unzip MARCS models. The zip file might be corrupted."
        echo "Please delete '$zip_file' and try downloading it manually again."
        return 1
    fi

    # Clean up the downloaded zip file
    rm -f "$zip_file"

    # Remove the model_list file if it exists, as it's no longer needed
    local model_list_file="$target_dir/model_list"
    if [ -f "$model_list_file" ]; then
        rm "$model_list_file"
        echo "Removed old model_list file."
    fi

    mark_download_complete "$target_dir"
    echo "MARCS atmospheres extraction complete."
}

# Download STAGGER model atmospheres (ZIP on Keeper)
download_stagger() {
    local target_dir="$STAGGER_PATH"
    local zip_url="${KEEPER_DL}?p=/atmospheres/average_stagger_grid_forTSv20.zip&dl=1"
    local zip_file="$TMP_PATH/average_stagger_grid_forTSv20.zip"

    if should_skip_download "$target_dir" "STAGGER atmospheres"; then
        return 0
    fi

    mkdir -p "$target_dir" "$TMP_PATH"

    if [ ! -f "$zip_file" ]; then
        echo "Downloading STAGGER atmospheres..."
        if ! wget -q --show-progress --continue -O "$zip_file" "$zip_url"; then
            echo "Error: failed to download STAGGER ZIP."
            rm -f "$zip_file"
            return 1
        fi
    fi

    echo "Unzipping STAGGER models to $target_dir..."
    if ! unzip -o "$zip_file" -d "$target_dir"; then
        echo "Error: failed to unzip STAGGER models."
        return 1
    fi

    rm -f "$zip_file"
    mark_download_complete "$target_dir"
    echo "STAGGER atmospheres extraction complete."
}

# Download whole NLTE grids for the listed elements (or 'all') from /dep-grids/<El>/.
# Per element: the 1D MARCS departure grid (.bin.zip, 1.7-27 GB) and its auxData index
# go to $NLTE_GRID_PATH/<El>/, the model atom(s) to $NLTE_ATOM_PATH/. The grids stay
# zipped: fetch_nlte_departures.py / setup_nlte.py --grid-dir read the zip directly.
# The 3D STAGGER grids are skipped unless NLTE_INCLUDE_3D=true.
# Most users want scripts/fetch_nlte_departures.py instead, which streams only the
# models of a parameter box (a few hundred MB) without keeping the grid.
download_nlte() {
    local elements=("$@")
    if [ "${#elements[@]}" -eq 0 ]; then
        echo "Error: --nlte-atoms needs element symbols (e.g. 'Fe Mg') or 'all'."
        return 1
    fi
    if [ "${elements[0]}" = "all" ]; then
        local listing
        listing=$(curl -sL "${KEEPER_API}?path=/dep-grids/") || return 1
        read -r -a elements <<< "$(python3 -c "
import json, sys
d = json.load(sys.stdin)
print(' '.join(x['folder_name'] for x in d.get('dirent_list', []) if x.get('is_dir') and x['folder_name'] != 'CH'))
" <<< "$listing")"
    fi

    local accept="atom.*,auxData_*MARCS*,NLTEgrid*MARCS*"
    if [ "${NLTE_INCLUDE_3D:-false}" = "true" ]; then
        accept="atom.*,auxData_*,NLTEgrid*"
    fi

    local status=0 el
    for el in "${elements[@]}"; do
        local listing entries
        listing=$(curl -sL "${KEEPER_API}?path=/dep-grids/${el}/" 2>/dev/null)
        entries=$(python3 -c "
import fnmatch, json, sys
try:
    d = json.loads(sys.stdin.read())
except ValueError:
    sys.exit(1)
pats = [p.strip().lower() for p in sys.argv[1].split(',')]
for x in d.get('dirent_list', []):
    if x.get('is_dir'):
        continue
    name = x['file_name']
    if 'stagger' in name.lower() and sys.argv[2] != 'true':
        continue
    if any(fnmatch.fnmatch(name.lower(), p) for p in pats):
        print(name + '\t' + x['file_path'] + '\t' + str(x.get('size', 0)))
" "$accept" "${NLTE_INCLUDE_3D:-false}" <<< "$listing") || { echo "Error: no NLTE folder for '${el}' on the share."; status=1; continue; }
        if [ -z "$entries" ]; then
            echo "Error: nothing to download for '${el}'."; status=1; continue
        fi

        local total
        total=$(awk -F'\t' '{s += $3} END {printf "%.1f", s / 1e9}' <<< "$entries")
        echo "NLTE ${el}: ${total} GB -> ${NLTE_GRID_PATH}/${el}/ (atoms -> ${NLTE_ATOM_PATH}/)"

        local name path size dest
        while IFS=$'\t' read -r name path size; do
            [ -z "$name" ] && continue
            if [[ "$name" == atom.* ]]; then
                dest="${NLTE_ATOM_PATH}/${name}"
            else
                dest="${NLTE_GRID_PATH}/${el}/${name}"
            fi
            mkdir -p "$(dirname "$dest")"
            if [ -f "$dest" ] && [ "$(wc -c < "$dest")" -eq "$size" ] && [ "$FORCE_DOWNLOAD" = false ]; then
                continue
            fi
            echo "  $name ($(awk -v b="$size" 'BEGIN {printf "%.2f", b / 1e9}') GB)"
            if ! wget -q --show-progress --continue -O "$dest" "${KEEPER_DL}?p=${path}&dl=1"; then
                echo "  Warning: failed to download $name (re-run to resume)"
                status=1
            fi
        done <<< "$entries"
    done

    if [ $status -eq 0 ]; then
        echo "NLTE download complete. Extract departures for your grid with e.g.:"
        echo "  python3 scripts/setup_nlte.py ${elements[*]} --grid-dir ${NLTE_GRID_PATH} --teff 4500:6500 --logg 3.5:5 --feh=-2:0.5"
    else
        echo "NLTE download finished with errors; re-run to fetch the missing files."
    fi
    return $status
}

# Download recommended line lists (from /linelist/ on Keeper)
download_linelists() {
    download_keeper_dir "/linelist/" "$LINELIST_PATH" "Line lists"
}

# Download gold sample dataset.
# Note: use scripts/download_gold_sample.py for ESO archive spectra;
# this option is for pre-packaged gold sample bundles if hosted on Keeper.
download_gold_sample() {
    if [ -d "$GOLD_SAMPLE_PATH" ] && [ "$(ls -A "$GOLD_SAMPLE_PATH" 2>/dev/null)" ]; then
        if should_skip_download "$GOLD_SAMPLE_PATH" "Gold sample"; then
            return 0
        fi
    fi
    echo "Gold sample: use scripts/download_gold_sample.py for ESO archive spectra."
    echo "  python scripts/download_gold_sample.py --output $GOLD_SAMPLE_PATH"
    return 0
}


# --- Main Script Logic ---

# If no arguments are provided, show usage
if [ "$#" -eq 0 ]; then
    usage
    exit 1
fi

# Parse command-line arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
        --output-dir)
            # Already handled in pre-scan; just consume the argument.
            shift
            ;;
        --force)
            FORCE_DOWNLOAD=true
            ;;
        --atmospheres)
            if [[ -z "$2" ]]; then
                echo "Error: --atmospheres requires an argument."
                exit 1
            fi

            if [[ "$2" == "MARCS" ]]; then
                download_marcs
            elif [[ "$2" == "STAGGER" ]]; then
                download_stagger
            elif [[ "$2" == "all" ]]; then
                download_marcs
                download_stagger
            else
                echo "Error: Invalid atmosphere type '$2'. Use 'MARCS', 'STAGGER', or 'all'."
                exit 1
            fi
            shift
            ;;
        --nlte-atoms)
            # Collect the element list (space-separated words, or one quoted string).
            shift
            nlte_elements=()
            while [[ "$#" -gt 0 && ! "$1" =~ ^-- ]]; do
                read -r -a _words <<< "$1"
                nlte_elements+=("${_words[@]}")
                shift
            done
            download_nlte "${nlte_elements[@]}"
            continue
            ;;
        --linelists)
            download_linelists
            ;;
        --gold-sample)
            download_gold_sample
            ;;
        --all)
            download_marcs
            download_stagger
            download_linelists
            echo "NLTE data is not part of --all (whole grids are 2-27 GB per element)."
            echo "Fetch what your grid needs with scripts/fetch_nlte_departures.py, or use --nlte-atoms <El...>."
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown parameter passed: $1"
            usage
            exit 1
            ;;
    esac
    shift
done

echo "All requested downloads are complete."
