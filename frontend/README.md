# LendWise frontend (React, Vite)

Start MongoDB and the backend first (see `../backend/README.md`). Then, from this folder, run:

```bash
npm install
npm run dev      # http://localhost:5173
```

`npm run build` writes the production files to `dist/`.

| Page | Path | API |
|---|---|---|
| Home | `/` | none |
| New assessment | `/assess` | `POST /agent` |
| Result | `/assessments/:id` | `GET /assessments/{id}`, `GET /assessments/{id}/report` |
| Policy chat | `/policy` | `POST /ask`, `GET /chats` |
| History | `/history` | `GET /assessments` |
| How it works | `/how-it-works` | none |

- The app calls relative `/api/...` paths. In development, the Vite proxy removes `/api` and forwards requests to `http://127.0.0.1:8000`; set `API_TARGET` to change the target. In Docker, nginx must do the same and serve `index.html` for the page paths listed above.
- Failed requests are not retried automatically because each request uses Gemini quota. The form keeps its values.
- **Try with sample data** (`src/examples.json`) only fills in the form. A backend test checks that the examples match the agent scenarios, including the missing occupation and the replacement for a removed job-time option, and that they produce the same outcome.
- `src/fields.js` defines the form fields. The form displays labels from `src/labels.json` while sending the original API values. The label list also includes values found only in older records.
- The form combines two training categories for renting, **1 to 3 years**, and **3 to 5 years**. For each, it sends the more common category: `tenant_furnished`, `UpTo2Years`, and `UpTo5Years`, respectively.
- The answer to **Has the applicant borrowed from this lender before?** is not sent. Selecting **No** clears the four history fields. Empty fields are omitted from the request.
- There is no login. Anyone who can access the app can see all assessments and questions.
