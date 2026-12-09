"""Run with: python -m unittest runner/test_pages.py  (needs only pyyaml and jsonschema)"""

import io
import json
import os
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import yaml
from jsonschema import Draft202012Validator

from runner import pages, report, spacesheep

ROOT = Path(__file__).resolve().parent.parent


def rec(**over):
    base = dict(request="L1-N2-001", type="activation-test", outcome="confirmed", reason=None,
                summary=dict(threshold=2.0, should_fire_above=1.0, should_not_fire_below=0.5),
                per_prompt=[dict(group="should_fire", prompt="a [[b]] c", token="b", act=3.0),
                            dict(group="should_not_fire", prompt="d [[e]] f", token="e", act=1.0)],
                model="m@sha", runner_commit="abc1234", request_commit="def5678", gpu="H200", date="2026-12-08")
    return {**base, **over}


class Response:
    def __init__(self, body=b"", status=200, headers=None):
        self.body, self.status, self.headers = body, status, headers or {}

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeSpacesheep:
    """Answers the MCP endpoint, the staged upload and the preview picture, and records every tool call."""

    def __init__(self, existing=None, public=True, fail=None):
        self.existing, self.public, self.fail, self.calls, self.uploaded = existing, public, fail, [], None

    def __call__(self, req, timeout=None):
        url = req.full_url
        if url.startswith("https://spacesheep.app/s/"):
            if not self.public:
                raise urllib.error.HTTPError(url, 404, "not found", {}, io.BytesIO())
            return Response()
        if url.startswith("https://upload.test/"):
            self.uploaded = req.data.decode()
            return Response(json.dumps({"sha": "sha1"}).encode())
        body = json.loads(req.data)
        if body["method"] != "tools/call":
            return Response(json.dumps({"jsonrpc": "2.0", "id": body.get("id"), "result": {}}).encode() if "id" in body else b"")
        name, args = body["params"]["name"], body["params"]["arguments"]
        self.calls.append((name, args))
        if name == self.fail:
            out = {"code": "refused", "message": "no"}
        elif name == "get_space":
            out = {"space": self.existing} if self.existing else {"code": "not_found", "message": "Space not found."}
        elif name == "create_upload":
            out = {"upload": {"upload_url": "https://upload.test/x"}}
        elif name == "create_space":
            out = {"space": {"id": "uuid-new", "url": f"https://spacesheep.dev/@lab/{args['slug']}"}}
        else:
            out = {"ok": True}
        msg = {"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": json.dumps(out)}]}}
        return Response(json.dumps(msg).encode(), headers={"Content-Type": "application/json"})


class TestRender(unittest.TestCase):
    def test_every_result_on_main_renders_with_its_chart_first(self):
        seen = set()
        for path in sorted((ROOT / "results").glob("*.yaml")):
            r = yaml.safe_load(path.read_text())
            page = pages.render(r, pages.load_request(r["request"]))
            self.assertIn(f"<title>{pages.html.escape(pages.title(r, pages.load_request(r['request'])))}</title>", page)
            self.assertNotIn("<script", page)
            if r["per_prompt"] and r["type"] != "custom":
                self.assertIn("<svg", page, path.name)
                self.assertLess(page.index("<svg"), page.index('class="tiles"'), path.name)
            seen.add(r["type"])
        self.assertTrue({"activation-test", "contrast", "steering", "ablation"} <= seen)

    def test_text_from_requests_is_escaped_and_the_target_is_marked(self):
        r = rec(per_prompt=[dict(group="should_fire", prompt='<img src=x> & [[<b>]] "q"', token="<b>", act=3.0)])
        page = pages.render(r, dict(neuron="L1-N2", side="+", hypothesis="fires on <script>alert(1)</script>"))
        self.assertNotIn("<img", page)
        self.assertNotIn("<script", page)
        self.assertIn("&lt;img src=x&gt; &amp; <mark>&lt;b&gt;</mark>", page)

    def test_a_record_with_nothing_to_draw_still_renders(self):
        page = pages.render(rec(type="custom", summary={}, per_prompt=[], outcome="inconclusive", reason="rejected: bad prompt"))
        self.assertNotIn("<svg", page)
        self.assertIn("rejected: bad prompt", page)

    def test_title_subheading_and_slug(self):
        r = rec(request="L63-N11058-001", outcome="refuted")
        request = dict(neuron="L63-N11058", side="+")
        # A title written in titles.yaml wins: plain words, not ids.
        self.assertEqual(pages.title(r, request), "Layer 63 neuron is not a legal-boilerplate digit neuron")
        self.assertEqual(pages.title(rec(request="L49-N24410-001")), "Accident vs purpose neuron found in layer 49")
        self.assertEqual(pages.technical(r, request), "L63-N11058+ activation test")
        # With none written, the neuron's label from its explanation; with no explanation, the ids.
        self.assertEqual(pages.label_of("L49-N24410"), "attributing malicious or hidden intent")
        with mock.patch.object(pages, "label_of", return_value="weekday names"):
            self.assertEqual(pages.title(rec(request="L9-N7-001", outcome="refuted")), "Layer 9 neuron: weekday names (refuted)")
        self.assertEqual(pages.title(rec()), "Layer 1 neuron activation test: confirmed")
        self.assertEqual(pages.title(rec(request="some-screen-001", type="custom")), "some-screen experiment: confirmed")
        self.assertEqual(pages.slug(r), "marin-hunt-l63-n11058-001")
        self.assertEqual(pages.subheading(r, dict(hypothesis="  It fires\n on digits. ")), "It fires on digits.")
        self.assertEqual(pages.subheading(r), "100% of the should-fire prompts were above the threshold and 50% of the should-not-fire prompts were below it.")
        self.assertLessEqual(len(pages.subheading(r, dict(hypothesis="word " * 80))), 140)


class TestPublish(unittest.TestCase):
    def test_a_new_result_is_created_public_and_checked(self):
        fake = FakeSpacesheep()
        r = rec()
        out = pages.publish_record(r, dict(neuron="L1-N2", side="+"), client=spacesheep.Client("ss_x", opener=fake))
        self.assertEqual(out, dict(url="https://spacesheep.dev/@lab/marin-hunt-l1-n2-001", space_id="uuid-new", created=True))
        self.assertEqual(r["public_page"], out["url"])
        self.assertEqual([c[0] for c in fake.calls], ["get_space", "create_upload", "create_space", "update_space"])
        self.assertEqual(fake.calls[2][1]["visibility"], "public")
        self.assertEqual(fake.calls[2][1]["files"], [{"path": "index.html", "staged_sha": "sha1"}])
        self.assertEqual(fake.calls[3][1]["visibility"], "public")
        self.assertIn("<h1>Layer 1 neuron activation test: confirmed</h1>", fake.uploaded)
        self.assertIn('<p class="tech">L1-N2+ activation test', fake.uploaded)

    def test_a_rerun_updates_the_same_space_and_makes_it_public_again(self):
        fake = FakeSpacesheep(existing={"id": "uuid-old", "url": "https://spacesheep.dev/@lab/marin-hunt-l1-n2-001",
                                        "head": {"id": "v7"}})
        out = pages.publish_record(rec(), client=spacesheep.Client("ss_x", opener=fake))
        self.assertEqual((out["space_id"], out["created"]), ("uuid-old", False))
        self.assertEqual([c[0] for c in fake.calls], ["get_space", "create_upload", "create_version", "update_space"])
        # The live version is named as the parent: without it spacesheep refuses a page another key published.
        self.assertEqual(fake.calls[2][1]["parent"], "v7")
        self.assertEqual(fake.calls[3][1], dict(space_id="uuid-old", title="Layer 1 neuron activation test: confirmed",
                                                description=pages.subheading(rec()), visibility="public"))

    def test_a_page_that_cannot_be_opened_signed_out_counts_as_not_published(self):
        r, log = rec(), []
        self.assertIsNone(pages.publish_record(r, client=spacesheep.Client("ss_x", opener=FakeSpacesheep(public=False)), log=log.append))
        self.assertNotIn("public_page", r)
        self.assertIn("can't be opened without signing in", log[0])

    def test_a_spacesheep_failure_never_fails_the_run(self):
        r, log = rec(), []
        self.assertIsNone(pages.publish_record(r, client=spacesheep.Client("ss_x", opener=FakeSpacesheep(fail="create_space")), log=log.append))
        self.assertNotIn("public_page", r)
        self.assertEqual(len(log), 1)

    def test_without_a_key_nothing_is_published(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            r = rec()
            self.assertIsNone(pages.publish_record(r))
            self.assertNotIn("public_page", r)

    def test_the_card_is_registered_only_when_station_house_is_configured(self):
        sent = []

        def opener(req, timeout=None):
            sent.append((req.full_url, req.headers, json.loads(req.data)))
            return Response()

        published = dict(url="https://spacesheep.dev/@lab/marin-hunt-l1-n2-001", space_id="uuid-new")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(pages.register_card(rec(), None, published, opener=opener))
        with mock.patch.dict(os.environ, {"STATIONHOUSE_URL": "https://sh.test/", "STATIONHOUSE_AGENT_SECRET": "s"}, clear=True):
            self.assertTrue(pages.register_card(rec(), None, published, opener=opener))
        (url, headers, card), = sent
        self.assertEqual(url, "https://sh.test/api/agent/experiment-cards")
        self.assertEqual(headers["X-agent-secret"], "s")
        self.assertEqual(card, dict(id="marin-hunt/L1-N2-001", projectId="marin-neuron-atlas", title="Layer 1 neuron activation test: confirmed",
                                    subheading=pages.subheading(rec()), at="2026-12-08T00:00:00Z", status="done",
                                    pageUrl=published["url"], spaceId="uuid-new"))


    def test_a_written_title_is_sent_as_final_and_an_existing_page_can_be_registered_alone(self):
        sent = []

        def station_house(req, timeout=None):
            sent.append(json.loads(req.data))
            return Response()

        fake = FakeSpacesheep(existing={"id": "uuid-old", "url": "https://spacesheep.dev/@lab/marin-hunt-l49-n24410-001"})
        r = rec(request="L49-N24410-001", type="contrast")
        with mock.patch.dict(os.environ, {"STATIONHOUSE_URL": "https://sh.test", "STATIONHOUSE_AGENT_SECRET": "s"}, clear=True):
            self.assertTrue(pages.register_existing(r, client=spacesheep.Client("ss_x", opener=fake), opener=station_house))
        (card,) = sent
        self.assertEqual(card["plainTitle"], "Accident vs purpose neuron found in layer 49")
        self.assertEqual((card["pageUrl"], card["spaceId"]), ("https://spacesheep.dev/@lab/marin-hunt-l49-n24410-001", "uuid-old"))
        # Nothing was published: only the page lookup reached spacesheep.
        self.assertEqual([c[0] for c in fake.calls], ["get_space"])
        # A result with no page is not registered.
        self.assertFalse(pages.register_existing(rec(), client=spacesheep.Client("ss_x", opener=FakeSpacesheep()), log=lambda m: None))


class TestRecord(unittest.TestCase):
    def test_the_comment_and_the_results_file_carry_the_link(self):
        r = rec(public_page="https://spacesheep.dev/@lab/marin-hunt-l1-n2-001")
        self.assertIn("Public page: https://spacesheep.dev/@lab/marin-hunt-l1-n2-001", report.comment(r))
        self.assertNotIn("Public page", report.comment(rec()))
        schema = json.loads((ROOT / "schema" / "result.schema.json").read_text())
        self.assertEqual(list(Draft202012Validator(schema).iter_errors(yaml.safe_load(report.dump(r)))), [])
        self.assertTrue(list(Draft202012Validator(schema).iter_errors({**r, "public_page": "http://elsewhere.test/x"})))


if __name__ == "__main__":
    unittest.main()
