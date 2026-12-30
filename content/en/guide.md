# Notation

<p>In Chapter 1, a row records the ingredients in one drink. With coffee in the first column and milk in the second, <math><mo>(</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo>)</mo></math> means two measures of coffee and three of milk. A second order adds a second row. Later, a row often represents one token in a sequence, with a column for each feature at that position.</p>

<h2 id="part-1">Shapes and indices</h2>

<p>We usually write input vectors as rows. For a batch of sequences of equal length, the shape of <math><mi>𝑋</mi></math> is often written as <math><mo>(</mo><mi>𝐵</mi><mo>,</mo><mi>𝑇</mi><mo>,</mo><mi>𝑑</mi><mo>)</mo></math>. Here <math><mi>𝐵</mi></math> counts sequences, <math><mi>𝑇</mi></math> counts positions in each sequence, and <math><mi>𝑑</mi></math> counts features at each position. Python indices start at zero, so <code>X[0, 2]</code> gives us all the features of the third position in the first sequence.</p>

<p>The axis order given in each section determines how to read a shape. In attention, <math><mi>𝐻</mi></math> often counts heads. For images, <math><mi>𝐻</mi></math> and <math><mi>𝑊</mi></math> usually denote height and width.</p>

<h2 id="part-2">Chapter and problem numbers</h2>

<p>In equations, <math><mi>𝑄</mi><mo>,</mo><mi>𝐾</mi><mo>,</mo><mi>𝑉</mi></math> stand for queries, keys and values. In the contents, T01 identifies the first chapter. F02 is a follow-up question. The link to § 1.1 beside it leads to the argument it draws on. Follow-ups are grouped by topic, so their numbers need not be consecutive. A Q, K or V followed by a number identifies an engineering problem.</p>

<p>Superscript numbers in brackets refer to sources within the current chapter. Follow a number to the reference or experimental record and use ↩ to return to the passage.</p>
