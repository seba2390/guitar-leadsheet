# Hearing the tuning

Can sound say which tuning a guitar is in, where the notes alone don't?

## The string network as judge: no (25 December 2026)

`judge.py`: under each of the ten tunings today's finder likes best, the notes are placed on the strings, and the string network says
whether that is what it hears. 100 train songs, all networks without the artist, the weights learned from the other artists.

| | Tuning right |
|---|---|
| The finder of today | 63 |
| with the best single sign of the network | 64 |
| with all that listens | 57 |
| with everything | 61 |

Taken two at a time, the network's signs put the right tuning above a wrong one in 60 to 67 of 100 cases; a coin gives 50. So something
is heard, but too little to overrule the finder.

Two reasons to expect that: the network says on *which* of the strings that can play it a note is, and the open lowest string is the only one that
can play its note, so on the very notes that give away a drop or lower tuning it has nothing to say (the sign "low open" is always 0).
And its songs were mostly in standard tuning.

The right tuning is among the finder's three likeliest in 79 of the 100 songs: 31 of 32 standard, 15 of 15 lower, 22 of 27 drop, 7 of 9 with
a capo, 4 of 8 open. The 9 unusual ones aren't on its list.
