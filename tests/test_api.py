import json

from conftest import FixedScore, png

PERSON_A = (10, 50, 50)
PERSON_B = (20, 50, 50)
NO_FACE = (0, 0, 0)
TWO_FACES = (10, 50, 255)


def post(client, id_bytes, selfie_bytes):
    return client.post(
        "/verify",
        files={
            "id_image": ("id.png", id_bytes, "image/png"),
            "selfie": ("selfie.png", selfie_bytes, "image/png"),
        },
    )


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["models"] == {"face_match": "fake", "liveness": "stub", "morph": "stub"}


def test_same_person_is_accepted(client):
    r = post(client, png(PERSON_A), png(PERSON_A))
    assert r.status_code == 200
    body = r.json()
    assert body["decision"] == "accept"
    assert body["reasons"] == []
    assert body["scores"]["face_match"] == 1.0
    assert set(body) == {"decision", "reasons", "scores", "thresholds", "models", "audit_id"}


def test_different_person_is_rejected(client):
    body = post(client, png(PERSON_A), png(PERSON_B)).json()
    assert body["decision"] == "reject"
    assert body["reasons"] == ["FACE_MISMATCH"]


def test_no_face_asks_for_retry(client):
    body = post(client, png(NO_FACE), png(NO_FACE)).json()
    assert body["decision"] == "retry"
    assert body["reasons"] == ["NO_FACE_ID", "NO_FACE_SELFIE"]
    assert body["scores"] == {"face_match": None, "liveness": None, "morph": None}


def test_two_faces_in_selfie_asks_for_retry(client):
    body = post(client, png(PERSON_A), png(TWO_FACES)).json()
    assert body["decision"] == "retry"
    assert body["reasons"] == ["MULTIPLE_FACES_SELFIE"]


def test_second_face_on_id_is_allowed(client):
    # ID cards carry a small ghost portrait; the largest face is used.
    body = post(client, png(TWO_FACES), png(PERSON_A)).json()
    assert body["decision"] == "accept"


def test_liveness_failure_rejects(make_client):
    c, _ = make_client(liveness=FixedScore("fixed", 0.1))
    with c:
        body = post(c, png(PERSON_A), png(PERSON_A)).json()
    assert body["decision"] == "reject"
    assert body["reasons"] == ["SELFIE_LIVENESS_FAIL"]


def test_morph_flag_rejects(make_client):
    c, _ = make_client(morph=FixedScore("fixed", 0.9))
    with c:
        body = post(c, png(PERSON_A), png(PERSON_A)).json()
    assert body["reasons"] == ["ID_MORPH_SUSPECTED"]


def test_all_failures_are_reported(make_client):
    c, _ = make_client(liveness=FixedScore("f", 0.0), morph=FixedScore("f", 1.0))
    with c:
        body = post(c, png(PERSON_A), png(PERSON_B)).json()
    assert body["reasons"] == ["FACE_MISMATCH", "SELFIE_LIVENESS_FAIL", "ID_MORPH_SUSPECTED"]


def test_not_an_image_is_400(client):
    r = post(client, b"not an image", png(PERSON_A))
    assert r.status_code == 400
    assert r.json()["detail"].startswith("id_image")


def test_missing_selfie_is_422(client):
    r = client.post("/verify", files={"id_image": ("id.png", png(PERSON_A), "image/png")})
    assert r.status_code == 422


def test_audit_log_has_one_line_per_request_and_no_image_data(make_client):
    c, audit_path = make_client()
    with c:
        ids = [post(c, png(PERSON_A), png(p)).json()["audit_id"] for p in (PERSON_A, PERSON_B)]
    lines = [json.loads(x) for x in audit_path.read_text().splitlines()]
    assert [x["audit_id"] for x in lines] == ids
    rec = lines[0]
    assert rec["decision"] == "accept"
    assert len(rec["input_sha256"]["id_image"]) == 64
    assert rec["latency_ms"] >= 0
    raw = audit_path.read_text()
    assert "iVBOR" not in raw  # no base64 PNG
