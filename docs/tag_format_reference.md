# Tag/FCSV compatibility: preserve the current workflow

The existing converters are unchanged. Their current outputs should be compared with real files that successfully initialize/register/backpropagate the user's specimens before proposing any migration.

There is primary documentation: MNI's [volume_io Tag Points reference](https://www.bic.mni.mcgill.ca/~david/volume_io/chapter2_8.html). It describes ASCII files holding coordinates for one or two volumes. A point or paired point can additionally carry a group of three numeric fields (weight, structure ID, patient ID) and a label string. Extra numeric fields are therefore not intrinsically invalid, and a working file need not match a minimal schematic character-for-character.

The earlier local audit found specific converter behaviors, not proof that all historical tags are unusable. For example, a numeric suffix may be accepted in a numeric metadata field even though substituting an anatomical word there would fail. Displayed labels, correspondence order and saved world coordinates still need to be checked against actual working examples.

Before changing anything, preserve a known successful source FCSV, its generated single-volume tag, any paired tag, the fitted XFM, and a loaded-volume example. Check them using the installed MINC reader/`transformtags`, verify which volume's coordinates are transformed, and compare homologous points numerically and in the viewer. Read the FCSV's saved RAS/LPS metadata and record any intentional conversion. Do not retroactively flip coordinates or relabel old files based only on a filename or a generic example.
