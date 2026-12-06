#!/usr/bin/env python3
# -*- python -*-
# -*- coding: utf-8 -*-
#
# michael a.g. aïvázis <michael.aivazis@para-sim.com>
# (c) 1998-2026 all rights reserved


"""
The pfg codec treats a commented out assignment as a comment, wherever it is, including as the
first line in the block of a section
"""


def test() -> None:
    """
    Decode pfg text with commented out assignments, and check the settings it holds
    """
    # support
    import io
    import journal
    import pyre
    from pyre.config.exceptions import DecodingError

    # get the codec
    codec = pyre.executive.configurator.codec(encoding="pfg")
    # make a channel for what goes wrong; it fires once all the checks are done
    channel = journal.firewall("pyre.tests.config.pfg")

    # the texts, and the settings each holds
    cases = [
        # a commented out assignment opens the block of a section
        ("a:\n    ; b = 0\n    c = 1\n", [("a.c", "1")]),
        # followed by a blank line
        ("a:\n    ; b = 0\n\n    c = 1\n", [("a.c", "1")]),
        # with a comment of its own
        ("a:\n    ; b = 0 ; why not\n    c = 1\n", [("a.c", "1")]),
        # between two assignments
        ("a:\n    b = 0\n    ; c = 1\n    d = 2\n", [("a.b", "0"), ("a.d", "2")]),
        # at the top level
        ("; a.b = 0\na:\n    c = 1\n", [("a.c", "1")]),
        # an assignment with a comment of its own
        ("a:\n    b = 0 ; c = 1\n", [("a.b", "0")]),
    ]
    # go through them
    for text, expected in cases:
        # carefully
        try:
            # decode the text
            events = codec.decode(uri="pfg_comments.pfg", source=io.StringIO(text), locator=None)
        # if it is refused
        except DecodingError as error:
            # say so
            channel.line(f"decoding {text!r} failed: {error}")
            # and move on
            continue
        # spell out the settings
        settings = [(".".join(event.key), event.value) for event in events]
        # if they are not the expected ones
        if settings != expected:
            # say so
            channel.line(f"decoding {text!r} gave {settings}, not {expected}")

    # if anything went wrong
    if channel.page:
        # complain
        channel.log()

    # all done
    return


# main
if __name__ == "__main__":
    # run the test
    test()


# end of file
