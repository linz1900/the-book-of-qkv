// Make an instrumented local copy without changing the production page.
import fs from 'node:fs'
const page=fs.readFileSync('output/The-Book-of-QKV.html','utf8')
const qa=fs.readFileSync('tools/qa-reader.js','utf8')
fs.mkdirSync('output',{recursive:true})
fs.writeFileSync('output/check.html',page.replace('</body>',()=>'<script>'+qa+'</script></body>'))
