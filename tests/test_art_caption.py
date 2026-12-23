"""The call under a chat-art picture ("Ho-Oh says: Place your bets!") must have no line-break point,
or Twitch splits it between the art's last row and the next line (Ho-Oh, 2026-12-22)."""
import unittest
from types import SimpleNamespace as NS

from saltystadium import config
from saltystadium.director import Director, chat_art_names

BREAKS = set(" -/\u2010\u2012\u2013\u2014\u00ad\u200b\t")


class Caption(unittest.TestCase):
    def call(self, name):
        d = NS(art_names={"x": name}, _last_art="x")
        return Director._art_call(d)

    def test_every_art_name_stays_on_one_unbroken_row(self):
        names = set(chat_art_names(config.load().chat.art_path).values())
        self.assertIn("Ho-Oh", names)
        for name in sorted(names) + ["Mr. Mime", "Farfetch'd", "Nidoran\u2640", "Porygon-Z", "Type: Null"]:
            text = self.call(name)
            self.assertFalse(BREAKS & set(text), (name, text))
            self.assertTrue(text.endswith("says:\u00b7Place\u00b7your\u00b7bets!"), text)
        self.assertEqual(self.call("Ho-Oh"), "Ho\u2011Oh\u00b7says:\u00b7Place\u00b7your\u00b7bets!")


if __name__ == "__main__":
    unittest.main()
