"""A declared site accepts only its own reports, up to its count; any other report fails the root."""

from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ElementTree

import memcheck

SITE = {"symbol": "decrypt_in_place", "kind": "UninitCondition", "max_count": 1, "reason": "decision"}


def report(kind, symbol, ip, origin="secret"):
  return {"kind": kind, "what": kind, "origin": origin, "frames": [{"ip": ip, "fn": symbol, "obj": "binary"}]}


class Accepted(unittest.TestCase):
  def test_a_declared_site_accepts_its_count_and_nothing_else(self):
    decision = report("UninitCondition", "decrypt_in_place", "0x10")
    self.assertEqual(memcheck.accepted([decision], [SITE]), ([decision], []))
    # Origin tracking can report one instruction twice; that is still one site.
    again = report("UninitCondition", "decrypt_in_place", "0x10")
    self.assertEqual(memcheck.accepted([decision, again], [SITE]), ([decision, again], []))
    # A second secret branch in the declared function exceeds its count, so both fail.
    second = report("UninitCondition", "decrypt_in_place", "0x20")
    self.assertEqual(memcheck.accepted([decision, second], [SITE]), ([], [decision, second]))
    # Another function, or another kind in the declared function, has no declaration.
    elsewhere = report("UninitCondition", "open_helper", "0x30")
    address = report("UninitValue", "decrypt_in_place", "0x40")
    self.assertEqual(memcheck.accepted([decision, elsewhere, address], [SITE]), ([decision], [elsewhere, address]))

  def test_a_site_accepts_only_its_origin(self):
    # A plain uninitialized read does not use the budget of a secret site, and the reverse.
    plain = report("UninitCondition", "decrypt_in_place", "0x10", "uninitialized")
    self.assertEqual(memcheck.accepted([plain], [SITE]), ([], [plain]))
    uninitialized = {**SITE, "origin": "uninitialized"}
    secret = report("UninitCondition", "decrypt_in_place", "0x10")
    self.assertEqual(memcheck.accepted([plain, secret], [uninitialized]), ([plain], [secret]))

  def test_s390x_message_does_not_cover_a_parameter_block(self):
    site = {"kind": "SyscallParam", "symbol": "compress", "operand": "KIMD(op2)", "max_count": 1}
    message = report("SyscallParam", "compress", "0x20")
    message["what"] = "Syscall param KIMD(op2) points to uninitialised byte(s)"
    state = {**message, "what": "Syscall param KIMD(parms) points to uninitialised byte(s)"}
    self.assertEqual(memcheck.accepted([message, state], [site]), ([message], [state]))

  def test_a_copy_count_belongs_to_one_caller_and_object(self):
    site = {"kind": "UninitCondition", "symbol": "memmove", "caller": "decode", "max_count": 1,
            "max_count_by_object": {"copy.so": 2}}
    first, second, third = [report("UninitCondition", "memmove", ip) for ip in ("0x10", "0x20", "0x30")]
    self.assertEqual(memcheck.accepted([first], [site]), ([], [first]))
    for row in (first, second, third):
      row["frames"].append({"fn": "decode", "ip": "0x40"})
    self.assertEqual(memcheck.accepted([first, second], [site]), ([], [first, second]))
    for row in (first, second, third):
      row["frames"][0]["obj"] = "/lib/copy.so"
    self.assertEqual(memcheck.accepted([first, second], [site]), ([first, second], []))
    self.assertEqual(memcheck.accepted([first, second, third], [site]), ([], [first, second, third]))
    second["frames"][1]["ip"] = "0x50"
    self.assertEqual(memcheck.accepted([first, second], [site]), ([], [first, second]))
    first["frames"][1]["fn"] = "elsewhere"
    self.assertEqual(memcheck.accepted([first], [site]), ([], [first]))


class Errors(unittest.TestCase):
  def test_leaks_are_not_reports_and_frames_keep_their_order(self):
    xml = """<?xml version="1.0"?><valgrindoutput>
<error><unique>0x1</unique><tid>1</tid><kind>Leak_PossiblyLost</kind>
<xwhat><text>64 bytes</text></xwhat><stack><frame><ip>0x1</ip><fn>main</fn></frame></stack></error>
<error><unique>0x2</unique><tid>1</tid><kind>UninitCondition</kind>
<what>Conditional jump or move depends on uninitialised value(s)</what>
<stack><frame><ip>0x10</ip><obj>/bin</obj><fn>inner</fn></frame><frame><ip>0x20</ip><fn>outer</fn></frame></stack>
</error></valgrindoutput>"""
    with tempfile.TemporaryDirectory() as temporary:
      path = Path(temporary) / "root.1.xml"
      path.write_text(xml)
      [error] = memcheck.errors(path)
    self.assertEqual(error["kind"], "UninitCondition")
    self.assertEqual([frame["fn"] for frame in error["frames"]], ["inner", "outer"])

  def test_only_an_allocation_origin_is_plain_uninitialized_memory(self):
    def origin(auxwhat):
      xml = (f"<error><kind>UninitCondition</kind><stack><frame><ip>0x1</ip></frame></stack>{auxwhat}</error>")
      return memcheck.origin(ElementTree.fromstring(xml))
    created = "<auxwhat>Uninitialised value was created{}</auxwhat>"
    self.assertEqual(origin(created.format(" by a client request")), "secret")
    self.assertEqual(origin(created.format(" by a stack allocation")), "uninitialized")
    self.assertEqual(origin(created.format(" by a heap allocation")), "uninitialized")
    # Memcheck names no source when it lost the origin; that can be a secret.
    self.assertEqual(origin(created.format("")), "secret")
    self.assertEqual(origin(""), "secret")
    # A syscall report gives the address first; the origin line decides.
    address = "<auxwhat>Address 0x1 is on thread 1's stack</auxwhat>"
    self.assertEqual(origin(address + created.format(" by a stack allocation")), "uninitialized")


if __name__ == "__main__":
  unittest.main()
