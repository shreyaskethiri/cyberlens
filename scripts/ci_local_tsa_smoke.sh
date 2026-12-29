#!/usr/bin/env bash
set -euo pipefail

openssl_bin="${OPENSSL_BIN:-openssl}"

tmp_dir="${CCTV_TSA_WORKDIR:-}"
if [[ -z "$tmp_dir" ]]; then
  tmp_dir="$(mktemp -d)"
  trap 'rm -rf "$tmp_dir"' EXIT
else
  mkdir -p "$tmp_dir"
fi

"$openssl_bin" req -new -x509 -newkey rsa:2048 -nodes \
  -keyout "$tmp_dir/ca.key" \
  -out "$tmp_dir/ca.crt" \
  -days 1 \
  -subj "/CN=PS-09 TEST_TSA CA (LOCAL ONLY)" \
  -addext "basicConstraints=critical,CA:TRUE" \
  -addext "keyUsage=critical,keyCertSign,cRLSign"

"$openssl_bin" req -new -newkey rsa:2048 -nodes \
  -keyout "$tmp_dir/tsa.key" \
  -out "$tmp_dir/tsa.csr" \
  -subj "/CN=PS-09 TEST_TSA Signer (LOCAL ONLY)"
cat > "$tmp_dir/tsa.ext" <<'EOF'
[ tsa_ext ]
basicConstraints=critical,CA:FALSE
keyUsage=critical,digitalSignature
extendedKeyUsage=critical,timeStamping
subjectKeyIdentifier=hash
authorityKeyIdentifier=keyid,issuer
EOF
"$openssl_bin" x509 -req -in "$tmp_dir/tsa.csr" \
  -CA "$tmp_dir/ca.crt" -CAkey "$tmp_dir/ca.key" -CAcreateserial \
  -days 1 -sha256 -extfile "$tmp_dir/tsa.ext" -extensions tsa_ext \
  -out "$tmp_dir/tsa.crt"

printf 'CCTV local test timestamp payload\n' > "$tmp_dir/payload.bin"
if [[ -n "${CCTV_TSA_IMPRINT:-}" ]]; then
  expected_imprint="$CCTV_TSA_IMPRINT"
  "$openssl_bin" ts -query -digest "$expected_imprint" -cert -out "$tmp_dir/request.tsq"
else
  expected_imprint="$(python -c 'import hashlib, pathlib, sys; print(hashlib.sha256(pathlib.Path(sys.argv[1]).read_bytes()).hexdigest())' "$tmp_dir/payload.bin")"
  "$openssl_bin" ts -query -data "$tmp_dir/payload.bin" -sha256 -cert -out "$tmp_dir/request.tsq"
fi
printf '01\n' > "$tmp_dir/serial"

# OpenSSL's TSA config parser treats backslashes in Windows paths as escapes.
# Keep shell file operations on the original path, but write forward-slash paths
# into the config file so native Windows OpenSSL can reopen the generated files.
config_tmp_dir="${tmp_dir//\\//}"

cat > "$tmp_dir/tsa.cnf" <<EOF
[ tsa ]
default_tsa = tsa_config1

[ tsa_config1 ]
serial = "$config_tmp_dir/serial"
crypto_device = builtin
signer_cert = "$config_tmp_dir/tsa.crt"
certs = "$config_tmp_dir/ca.crt"
signer_key = "$config_tmp_dir/tsa.key"
signer_digest = sha256
default_policy = 1.3.6.1.4.1.55555.1
other_policies = 1.3.6.1.4.1.55555.2
digests = sha256, sha384, sha512
accuracy = secs:1
ordering = no
tsa_name = yes
ess_cert_id_chain = no
ess_cert_id_alg = sha256
EOF

"$openssl_bin" ts -reply -config "$tmp_dir/tsa.cnf" \
  -queryfile "$tmp_dir/request.tsq" -out "$tmp_dir/response.tsr"
"$openssl_bin" ts -verify -queryfile "$tmp_dir/request.tsq" \
  -in "$tmp_dir/response.tsr" -CAfile "$tmp_dir/ca.crt"
"$openssl_bin" ts -reply -in "$tmp_dir/response.tsr" -text
"$openssl_bin" ts -reply -in "$tmp_dir/response.tsr" -token_out -out "$tmp_dir/token.der"
if [[ -n "${CCTV_TSA_IMPRINT:-}" ]]; then
  "$openssl_bin" ts -verify -token_in -in "$tmp_dir/token.der" \
    -digest "$expected_imprint" -CAfile "$tmp_dir/ca.crt" -purpose timestampsign
else
  "$openssl_bin" ts -verify -token_in -in "$tmp_dir/token.der" \
    -data "$tmp_dir/payload.bin" -CAfile "$tmp_dir/ca.crt" -purpose timestampsign
fi

TSA_CA_FILE="$tmp_dir/ca.crt" \
CCTV_TSA_TOKEN_PATH="$tmp_dir/token.der" \
CCTV_TSA_PAYLOAD_PATH="$tmp_dir/payload.bin" \
CCTV_TSA_EXPECTED_IMPRINT="$expected_imprint" \
python - <<'PY'
import base64
import hashlib
import os
from pathlib import Path

from cctv_forensics.m2_integrity.signer import RFC3161Client

token_der = Path(os.environ["CCTV_TSA_TOKEN_PATH"]).read_bytes()
payload = Path(os.environ["CCTV_TSA_PAYLOAD_PATH"]).read_bytes()
token = {
    "is_simulated": False,
    "token_der_b64": base64.b64encode(token_der).decode("ascii"),
}
digest = os.environ["CCTV_TSA_EXPECTED_IMPRINT"]
if not RFC3161Client().verify_timestamp_token(
    token, digest, tsa_ca_file=os.environ["TSA_CA_FILE"]
):
    raise SystemExit("Python RFC 3161 verification failed")
print("Python RFC 3161 verification: OK")
PY
