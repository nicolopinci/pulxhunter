let globalData = [];
let originalColumns = [];
let sortCol = null;
let sortAsc = true;

const id_cols = ['4XMMSRCID', '4XMMName', 'OBS_ID'];
const rel_cols = ['Fpeak4XMM', 'EP_1_FLUX', 'EP_2_FLUX', 'EP_3_FLUX', 'EP_4_FLUX', 
                  'EP_5_FLUX', 'EP_8_FLUX', 'EP_9_FLUX', 'VAR_FLAG', 'HRSoft', 'HRHard'];
const inference_cols = ["log(prob)", "z-score", "Prediction"];

async function runInference() {
    const csvText = document.getElementById('csvInput').value;
    const statusEl = document.getElementById('status');
    const runBtn = document.getElementById('runBtn');
    
    if (!csvText.trim()) { alert("Please paste valid CSV/TSV data."); return; }

    statusEl.innerText = "Parsing data and loading model...";
    runBtn.disabled = true;
    document.getElementById('resultsCard').style.display = 'none';

    const cleanedText = csvText.trim();

    Papa.parse(cleanedText, {
        header: true,
        skipEmptyLines: true,
        delimiter: "", 
        transformHeader: function(header) {
            return header.trim();
        },
        complete: async function(results) {
            try {
                const data = results.data;
                
                originalColumns = Object.keys(data[0]).filter(h => h !== "" && h !== "_parsed_extra");

                const requiredAll = [...id_cols, ...rel_cols];
                const missingCols = requiredAll.filter(c => !originalColumns.includes(c));
                
                if (missingCols.length > 0) {
                    throw new Error(`Missing compulsory columns:\n${missingCols.join(', ')}`);
                }

                const seen = new Set();
                const uniqueData = [];
                data.forEach(row => {
                    const rowStr = JSON.stringify(row);
                    if (!seen.has(rowStr)) { seen.add(rowStr); uniqueData.push(row); }
                });

                const N = uniqueData.length;
                const flatInput = new Float64Array(N * rel_cols.length);
                
                uniqueData.forEach((row, i) => {
                    rel_cols.forEach((col, j) => {
                        let rawVal = row[col];
                        let val = 0.0;

                        if (rawVal !== undefined && rawVal !== null) {
                            rawVal = String(rawVal).trim().toLowerCase();
                            if (rawVal === 'false') val = 0.0;
                            else if (rawVal === 'true') val = 1.0;
                            else if (rawVal !== '') val = parseFloat(rawVal);
                        }
                        
                        if (isNaN(val)) val = 0.0;
                        if (col === 'VAR_FLAG') val = parseInt(val, 10);
                        
                        flatInput[i * rel_cols.length + j] = val;
                    });
                });

                const binaryString = atob(modelBase64);
                const bytes = new Uint8Array(binaryString.length);
                for (let i = 0; i < binaryString.length; i++) {
                    bytes[i] = binaryString.charCodeAt(i);
                }
                const session = await ort.InferenceSession.create(bytes);

                statusEl.innerText = "Running inference natively...";
                const tensor = new ort.Tensor('float64', flatInput, [N, rel_cols.length]);
                const inferenceResults = await session.run({ double_input: tensor });
                
                const outputName = session.outputNames.find(n => n.includes("probabilities")) || session.outputNames[1];
                const outputTensor = inferenceResults[outputName];
                const probsFlat = outputTensor.data; 
                
                const dims = outputTensor.dims;
                const numComponents = (dims && dims.length > 1) ? dims[1] : 2;

                const eps = Number.EPSILON;
                const threshold = -1.5;

                globalData = uniqueData.map((row, i) => {
                    let pClass1 = probsFlat[i * numComponents + 1]; 
                    
                    pClass1 = 1.0 - pClass1;
                    
                    let logProb = Math.log10(pClass1 + eps);
                    let p_for_z = Math.pow(10, logProb); 
                    
                    let zScoreRaw;
                    if (p_for_z >= 1.0) zScoreRaw = Infinity;
                    else if (p_for_z <= 0.0) zScoreRaw = -Infinity;
                    else zScoreRaw = jStat.normal.inv(p_for_z, 0, 1);
                    
                    let zScoreFormatted;
                    if (isNaN(zScoreRaw) || zScoreRaw > 8 || zScoreRaw === Infinity) zScoreFormatted = "> 8.00";
                    else if (zScoreRaw === -Infinity) zScoreFormatted = "< 8.00";
                    else zScoreFormatted = zScoreRaw.toFixed(4);

                    let prediction = logProb >= threshold ? "Candidate" : "Not candidate";

                    return {
                        ...row,
                        "log(prob)": logProb.toFixed(4),
                        "z-score": zScoreFormatted,
                        "Prediction": prediction
                    };
                });

                document.getElementById('exportBtn').disabled = false;
                document.getElementById('resultsCard').style.display = 'block';
                statusEl.innerText = `Inference complete. Processed ${N} unique rows.`;
                runBtn.disabled = false;

                sortCol = null;
                renderTable();

            } catch (err) {
                console.error(err);
                statusEl.innerText = "Error: " + err.message;
                runBtn.disabled = false;
            }
        }
    });
}

function getActiveHeaders() {
    const showOnlyRelevant = document.getElementById('toggleCols').checked;
    
    const other_cols = originalColumns.filter(c => !id_cols.includes(c) && !rel_cols.includes(c));
    
    if (showOnlyRelevant) {
        return [...id_cols, ...inference_cols, ...rel_cols];
    } else {
        return [...id_cols, ...inference_cols, ...rel_cols, ...other_cols];
    }
}

function handleSort(col) {
    if (sortCol === col) {
        sortAsc = !sortAsc; 
    } else {
        sortCol = col;
        sortAsc = true;     
    }

    globalData.sort((a, b) => {
        let valA = a[col];
        let valB = b[col];

        valA = valA !== undefined ? valA : "";
        valB = valB !== undefined ? valB : "";

        let numA = parseFloat(valA);
        let numB = parseFloat(valB);

        if (col === "z-score") {
            if (valA === "> 8.00") numA = 999;
            if (valA === "< 8.00") numA = -999;
            if (valB === "> 8.00") numB = 999;
            if (valB === "< 8.00") numB = -999;
        }

        if (!isNaN(numA) && !isNaN(numB) && valA !== "" && valB !== "") {
            return sortAsc ? numA - numB : numB - numA;
        }

        let strA = String(valA).toLowerCase();
        let strB = String(valB).toLowerCase();
        
        if (strA < strB) return sortAsc ? -1 : 1;
        if (strA > strB) return sortAsc ? 1 : -1;
        return 0;
    });

    renderTable();
}

function applyStickyColumns() {
    const thead = document.querySelector('#outputTable thead');
    const tbody = document.querySelector('#outputTable tbody');
    const ths = thead.querySelectorAll('th');
    const rows = tbody.querySelectorAll('tr');
    
    let leftOffset = 0;
    
    for (let i = 0; i < 3; i++) {
        if (!ths[i]) continue;
        
        ths[i].style.position = 'sticky';
        ths[i].style.left = leftOffset + 'px';
        ths[i].style.zIndex = '3'; 
        
        if (i === 2) ths[i].classList.add('sticky-divider');
        
        rows.forEach(row => {
            const td = row.children[i];
            if (td) {
                td.classList.add('sticky-col');
                td.style.position = 'sticky';
                td.style.left = leftOffset + 'px';
                td.style.zIndex = '1';
                td.style.backgroundColor = 'var(--surface)';
                
                if (i === 2) td.classList.add('sticky-divider');
            }
        });
        
        leftOffset += ths[i].offsetWidth;
    }
}

function renderTable() {
    const thead = document.querySelector('#outputTable thead');
    const tbody = document.querySelector('#outputTable tbody');
    thead.innerHTML = ''; 
    tbody.innerHTML = '';

    const headers = getActiveHeaders();
    
    let trHead = document.createElement('tr');
    headers.forEach(h => {
        let th = document.createElement('th');
        th.innerText = h;
        th.onclick = () => handleSort(h);
        
        if (sortCol === h) {
            th.classList.add(sortAsc ? 'sort-asc' : 'sort-desc');
        }
        
        trHead.appendChild(th);
    });
    thead.appendChild(trHead);

    globalData.forEach(row => {
        let tr = document.createElement('tr');
        headers.forEach(h => {
            let td = document.createElement('td');
            
            if (h === "Prediction") {
                let span = document.createElement('span');
                span.innerText = row[h];
                span.className = row[h] === "Candidate" ? "badge-candidate" : "badge-not";
                td.appendChild(span);
            } else {
                td.innerText = row[h] !== undefined ? row[h] : "";
            }
            
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });

    applyStickyColumns();
}

function toggleDarkMode() {
    document.body.classList.toggle('dark-mode');
}


function exportCSV() {
    if (!globalData || globalData.length === 0) return;
    
    const headers = getActiveHeaders();
    let csvContent = headers.join(",") + "\n";
    
    globalData.forEach(row => {
        let rowArr = headers.map(h => {
            let val = row[h] !== undefined ? String(row[h]) : "";
            if (val.includes(',') || val.includes('"')) {
                return `"${val.replace(/"/g, '""')}"`;
            }
            return val;
        });
        csvContent += rowArr.join(",") + "\n";
    });

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement("a");
    const url = URL.createObjectURL(blob);
    
    link.setAttribute("href", url);
    link.setAttribute("download", "pulx_hunter_results.csv");
    link.style.visibility = 'hidden';
    
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
}
