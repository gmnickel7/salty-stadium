import unittest

from saltystadium.chatwindow import name_colour, new_lines, split_emotes


def L(*names):
    return [{"user": n, "text": "hi " + n} for n in names]


class NewLinesTest(unittest.TestCase):
    def test_first_snapshot_shows_everything(self):
        self.assertEqual(new_lines([], L("a", "b")), L("a", "b"))

    def test_only_the_new_tail(self):
        self.assertEqual(new_lines(L("a", "b", "c"), L("b", "c", "d", "e")), L("d", "e"))

    def test_full_window_scrolled(self):
        self.assertEqual(new_lines(L(*"abcdef"), L(*"cdefgh")), L("g", "h"))

    def test_unchanged_gives_nothing(self):
        self.assertEqual(new_lines(L("a", "b"), L("a", "b")), [])

    def test_no_overlap_means_all_new(self):
        self.assertEqual(new_lines(L(*"abcdef"), L(*"uvwxyz")), L(*"uvwxyz"))


class LooksTest(unittest.TestCase):
    def test_colour_is_stable(self):
        self.assertEqual(name_colour("Alice"), name_colour("alice"))

    def test_emote_words_marked(self):
        self.assertEqual(split_emotes("gg KEKW red PogChamp", {"KEKW", "PogChamp"}),
                         [("gg ", False), ("KEKW", True), (" red ", False), ("PogChamp", True)])
        self.assertEqual(split_emotes("no emotes here", set()), [("no emotes here", False)])


if __name__ == "__main__":
    unittest.main()
