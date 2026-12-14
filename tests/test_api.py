"""
Unit and integration tests for FastAPI backend endpoints, session authorization,
and per-user data isolation (/auth/*, /samples, /analyze, /analyze_sample, /history).
"""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cv2
from fastapi.testclient import TestClient

from src.api.app import app
from src.api.auth_db import AuthDatabase


class TestFastAPIEndpoints(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.temp_auth_db = AuthDatabase(Path(cls._tmpdir.name) / "test_neurovision.db")
        cls._patcher = patch("src.api.app.auth_db", cls.temp_auth_db)
        cls._patcher.start()

    @classmethod
    def tearDownClass(cls):
        cls._patcher.stop()
        cls._tmpdir.cleanup()

    def test_health_endpoint(self):
        client = TestClient(app)
        response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "online")
        self.assertIn("device", data)
        self.assertIn("models_available", data)

    def test_unauthenticated_requests_are_rejected(self):
        client = TestClient(app)
        dash = client.get("/", follow_redirects=False)
        self.assertEqual(dash.status_code, 302)
        self.assertEqual(dash.headers["location"], "/login")

        self.assertEqual(client.get("/auth/me").status_code, 401)
        self.assertEqual(client.get("/samples").status_code, 401)
        self.assertEqual(client.get("/history").status_code, 401)
        self.assertEqual(client.post("/analyze_sample", data={"sample_id": "seg_glioma"}).status_code, 401)

    def test_samples_and_analyze_endpoints_authenticated(self):
        client = TestClient(app)
        login_res = client.post(
            "/auth/login",
            json={"username": "admin", "password": "neurovision"},
        )
        self.assertEqual(login_res.status_code, 200)
        self.assertTrue(login_res.json()["authenticated"])

        samples_res = client.get("/samples")
        self.assertEqual(samples_res.status_code, 200)
        samples = samples_res.json()["samples"]
        self.assertIsInstance(samples, list)
        self.assertGreater(len(samples), 0)

        # Upload a real Brain MRI scan when available (DATASET or bundled samples/)
        import config
        real_scans = list((config.CLASSIFICATION_TEST_DIR / "glioma").glob("*"))[:1]
        if not real_scans and (config.BASE_DIR / "samples" / "glioma.png").is_file():
            real_scans = [config.BASE_DIR / "samples" / "glioma.png"]
        if real_scans:
            with open(real_scans[0], "rb") as f:
                img_bytes = io.BytesIO(f.read())
            up_name = real_scans[0].name
        else:
            synth_img = np.zeros((128, 128), dtype=np.uint8)
            cv2.circle(synth_img, (64, 64), 50, 180, -1)
            cv2.circle(synth_img, (64, 64), 15, 255, -1)
            _, encoded_png = cv2.imencode(".png", synth_img)
            img_bytes = io.BytesIO(encoded_png.tobytes())
            up_name = "synthetic_scan.png"

        response = client.post(
            "/analyze",
            files={"file": (up_name, img_bytes, "image/png")},
            data={
                "spacing_x": 1.0,
                "spacing_y": 1.0,
                "slice_thickness_z": 3.0,
                "do_skull_strip": "true",
                "triage_threshold": 0.5,
            },
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["owner"], "admin")
        if real_scans:
            self.assertTrue(data["is_valid_mri"])
        self.assertIn("analysis_id", data)
        self.assertIn("triage", data)
        self.assertIn("volumetry", data)
        self.assertIn("images", data)
        self.assertTrue(data["images"]["raw_scan"].startswith("data:image/png;base64,"))

        # Verify non-brain scan (e.g. kidney) is explicitly rejected by Stage 1 gate
        kidney = np.zeros((256, 256), dtype=np.uint8)
        cv2.ellipse(kidney, (128, 130), (108, 82), 0, 0, 360, 55, -1)
        cv2.ellipse(kidney, (72, 128), (22, 38), 15, 0, 360, 165, -1)
        cv2.ellipse(kidney, (184, 128), (22, 38), -15, 0, 360, 165, -1)
        cv2.circle(kidney, (128, 155), 14, 230, -1)
        _, kidney_png = cv2.imencode(".png", kidney)
        reject_res = client.post(
            "/analyze",
            files={"file": ("kidney_scan.png", io.BytesIO(kidney_png.tobytes()), "image/png")},
        )
        self.assertEqual(reject_res.status_code, 200)
        self.assertFalse(reject_res.json()["is_valid_mri"])

        # Preset sample endpoint
        sample_res = client.post(
            "/analyze_sample",
            data={
                "sample_id": samples[0]["id"],
                "spacing_x": 1.0,
                "spacing_y": 1.0,
                "slice_thickness_z": 3.0,
                "do_skull_strip": "true",
            },
        )
        self.assertEqual(sample_res.status_code, 200)
        self.assertIn("analysis_id", sample_res.json())

    def test_cross_user_data_isolation_and_logout(self):
        client_a = TestClient(app)
        login_a = client_a.post(
            "/auth/register",
            json={"username": "user_alpha", "email": "alpha@neuro.edu", "password": "pass_alpha"},
        )
        self.assertEqual(login_a.status_code, 200)

        samples = client_a.get("/samples").json()["samples"]
        run_a = client_a.post(
            "/analyze_sample",
            data={"sample_id": samples[0]["id"]},
        )
        self.assertEqual(run_a.status_code, 200)
        run_a_id = run_a.json()["analysis_id"]

        hist_a = client_a.get("/history").json()["history"]
        self.assertTrue(any(item["id"] == run_a_id for item in hist_a))

        # Second distinct user signs up in a separate client session
        client_b = TestClient(app)
        login_b = client_b.post(
            "/auth/register",
            json={"username": "user_beta", "email": "beta@neuro.edu", "password": "pass_beta"},
        )
        self.assertEqual(login_b.status_code, 200)

        # User B must have empty history and cannot access User A's scan report
        hist_b = client_b.get("/history").json()["history"]
        self.assertEqual(len(hist_b), 0)
        forbidden_fetch = client_b.get(f"/history/{run_a_id}")
        self.assertEqual(forbidden_fetch.status_code, 404)

        # Wrong password rejected
        bad = TestClient(app).post(
            "/auth/login",
            json={"username": "user_beta", "password": "wrong"},
        )
        self.assertEqual(bad.status_code, 401)

        # Logout revokes session token immediately
        out = client_b.post("/auth/logout")
        self.assertEqual(out.status_code, 200)
        self.assertEqual(client_b.get("/auth/me").status_code, 401)

    def test_analyze_url_ssrf_guard_and_inference(self):
        unauth = TestClient(app).post(
            "/analyze_url",
            json={"image_url": "https://example.com/brain.png"},
        )
        self.assertEqual(unauth.status_code, 401)

        client = TestClient(app)
        login_res = client.post(
            "/auth/login",
            json={"username": "admin", "password": "neurovision"},
        )
        self.assertEqual(login_res.status_code, 200)

        samples = client.get("/samples").json()["samples"]
        with open(samples[0]["path"], "rb") as f:
            sample_bytes = f.read()

        # Private/loopback/non-http URLs must be rejected
        for bad_url in [
            "http://127.0.0.1:8000/favicon.ico",
            "http://localhost:8000/health",
            "file:///etc/passwd",
        ]:
            resp = client.post("/analyze_url", json={"image_url": bad_url})
            self.assertEqual(resp.status_code, 400)

        with patch("src.api.app._download_public_image", return_value=(sample_bytes, "web_glioma.png")):
            ok = client.post(
                "/analyze_url",
                json={"image_url": "https://example.com/web_glioma.png"},
            )
        self.assertEqual(ok.status_code, 200)
        body = ok.json()
        self.assertTrue(body["is_valid_mri"])
        self.assertIn("analysis_id", body)

    def test_admin_panel_rbac_users_scans_settings_and_audit(self):
        # Standard researcher cannot access admin endpoints (403)
        res_client = TestClient(app)
        reg = res_client.post(
            "/auth/register",
            json={"username": "dr_patil", "email": "patil@hospital.org", "password": "pass_patil"},
        )
        self.assertEqual(reg.status_code, 200)
        self.assertEqual(reg.json()["user"]["role"], "researcher")
        self.assertEqual(res_client.get("/admin/overview").status_code, 403)
        self.assertEqual(res_client.get("/admin/users").status_code, 403)
        self.assertEqual(res_client.get("/admin/scans").status_code, 403)

        # Researcher runs a sample scan
        samples = res_client.get("/samples").json()["samples"]
        run_res = res_client.post("/analyze_sample", data={"sample_id": samples[0]["id"]})
        self.assertEqual(run_res.status_code, 200)
        scan_id = run_res.json()["analysis_id"]

        # Admin signs in
        adm_client = TestClient(app)
        adm_login = adm_client.post(
            "/auth/login",
            json={"username": "admin", "password": "neurovision"},
        )
        self.assertEqual(adm_login.status_code, 200)
        self.assertEqual(adm_login.json()["user"]["role"], "admin")
        admin_id = adm_login.json()["user"]["id"]

        # Overview + model telemetry + global scans list
        ov = adm_client.get("/admin/overview")
        self.assertEqual(ov.status_code, 200)
        ov_data = ov.json()
        self.assertGreaterEqual(ov_data["overview"]["users"]["total"], 2)
        self.assertGreaterEqual(ov_data["overview"]["scans"]["total"], 1)
        self.assertEqual(len(ov_data["system"]["models"]), 4)

        scans = adm_client.get("/admin/scans").json()["scans"]
        self.assertTrue(any(s["id"] == scan_id and s["owner"] == "dr_patil" for s in scans))
        inspect = adm_client.get(f"/admin/scans/{scan_id}")
        self.assertEqual(inspect.status_code, 200)

        # Create user via Admin Panel, disable & revoke session, reset password, delete
        created = adm_client.post(
            "/admin/users",
            json={
                "username": "lab_tech",
                "email": "tech@hospital.org",
                "password": "initial_pw",
                "role": "researcher",
            },
        )
        self.assertEqual(created.status_code, 200)
        tech_id = created.json()["user"]["id"]

        # Admin cannot demote or disable self
        self.assertEqual(
            adm_client.patch(f"/admin/users/{admin_id}", json={"is_active": False}).status_code, 400
        )
        self.assertEqual(
            adm_client.patch(f"/admin/users/{admin_id}", json={"role": "researcher"}).status_code, 400
        )

        # Disable dr_patil -> existing session & login blocked (401/403)
        patil_user = next(u for u in adm_client.get("/admin/users").json()["users"] if u["username"] == "dr_patil")
        dis = adm_client.patch(f"/admin/users/{patil_user['id']}", json={"is_active": False})
        self.assertEqual(dis.status_code, 200)
        self.assertEqual(res_client.get("/auth/me").status_code, 401)
        self.assertEqual(
            TestClient(app).post("/auth/login", json={"username": "dr_patil", "password": "pass_patil"}).status_code,
            403,
        )

        # Reset lab_tech password & verify new login works
        rst = adm_client.patch(f"/admin/users/{tech_id}", json={"new_password": "updated_pw", "role": "admin"})
        self.assertEqual(rst.status_code, 200)
        self.assertEqual(rst.json()["user"]["role"], "admin")
        tech_login = TestClient(app).post(
            "/auth/login", json={"username": "lab_tech", "password": "updated_pw"}
        )
        self.assertEqual(tech_login.status_code, 200)

        # Settings: lock public registration temporarily then restore
        lock = adm_client.put(
            "/admin/settings",
            json={
                "strict_brain_ood_gate": True,
                "default_triage_threshold": 0.6,
                "default_skull_strip": True,
                "allow_public_registration": False,
            },
        )
        self.assertEqual(lock.status_code, 200)
        self.assertEqual(
            TestClient(app).post(
                "/auth/register",
                json={"username": "blocked_u", "email": "b@test.org", "password": "abcd"},
            ).status_code,
            403,
        )
        adm_client.put(
            "/admin/settings",
            json={
                "strict_brain_ood_gate": True,
                "default_triage_threshold": 0.5,
                "default_skull_strip": True,
                "allow_public_registration": True,
            },
        )

        # Delete scan + delete user + verify audit log populated
        self.assertEqual(adm_client.delete(f"/admin/scans/{scan_id}").status_code, 200)
        self.assertEqual(adm_client.delete(f"/admin/users/{tech_id}").status_code, 200)
        audit = adm_client.get("/admin/audit").json()["audit_logs"]
        actions = {ev["action"] for ev in audit}
        self.assertIn("ADMIN_CREATE_USER", actions)
        self.assertIn("ADMIN_UPDATE_USER", actions)
        self.assertIn("ADMIN_DELETE_SCAN", actions)
        self.assertIn("ADMIN_DELETE_USER", actions)
        self.assertIn("ADMIN_UPDATE_SETTINGS", actions)


if __name__ == "__main__":
    unittest.main()
