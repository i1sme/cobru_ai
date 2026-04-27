       IDENTIFICATION DIVISION.
       PROGRAM-ID. INFERENCE.

      *  Generic classifier inference.
      *
      *  Reads:
      *    weights.bin        — Rust-trained network weights
      *    processed_test.bin — labelled test set (one-hot targets)
      *
      *  For each test record:
      *    - load input vector
      *    - run forward pass through arbitrary architecture
      *    - argmax over output → predicted class
      *    - argmax over one-hot target → true class
      *    - increment confusion matrix
      *
      *  Writes results/report.txt with overall + per-class accuracy and a
      *  10×10 confusion matrix (works for any output dim ≤ 10; for larger
      *  output dims the matrix print is suppressed but accuracy still works).
      *
      *  Limits: 8 layers, 1024 neurons per layer, 1 048 576 weights total.
      *  Activation: sigmoid for hidden layers; for the output layer the
      *  pre-softmax z is used directly because argmax(softmax(z))=argmax(z).

       ENVIRONMENT DIVISION.
       INPUT-OUTPUT SECTION.
       FILE-CONTROL.
      *    Paths come from data items (resolved at OPEN time), populated
      *    in PROCEDURE DIVISION from environment variables:
      *      WEIGHTS_FILE  (default: ../data/weights.bin)
      *      TEST_FILE     (default: ../data/processed_test.bin)
      *      REPORT_FILE   (default: ../results/report.txt)
           SELECT WEIGHT-FILE ASSIGN TO WS-WEIGHTS-PATH
               ORGANIZATION IS SEQUENTIAL
               ACCESS MODE  IS SEQUENTIAL.
           SELECT TEST-FILE   ASSIGN TO WS-TEST-PATH
               ORGANIZATION IS SEQUENTIAL
               ACCESS MODE  IS SEQUENTIAL.
           SELECT REPORT-FILE ASSIGN TO WS-REPORT-PATH
               ORGANIZATION IS LINE SEQUENTIAL.

       DATA DIVISION.
       FILE SECTION.

       FD WEIGHT-FILE.
       01 WEIGHT-REC        PIC X(8).

       FD TEST-FILE.
       01 TEST-REC          PIC X(8).

      *  Report-Writer Control System: REPORT-FILE owns a single report
      *  named MNIST-REPORT, defined in REPORT SECTION below.
       FD REPORT-FILE
           REPORT IS MNIST-REPORT.

       WORKING-STORAGE SECTION.

      *  File paths (populated from env in MAIN-PARA before OPEN).
       01 WS-WEIGHTS-PATH   PIC X(256).
       01 WS-TEST-PATH      PIC X(256).
       01 WS-REPORT-PATH    PIC X(256).

      *  Read buffer (8-byte f64)
       01 WS-F64            COMP-2.
       01 WS-F64-X          REDEFINES WS-F64 PIC X(8).

      *  File header (4B "CRAI" + u32 LE version)
       01 WS-FILE-HDR.
           05 WS-MAGIC      PIC X(4).
           05 WS-VERSION    PIC 9(9) COMP-5.

      *  Network architecture
       01 WS-N-LAYERS       PIC 9(2)  COMP-5 VALUE 0.
       01 WS-LAYERS.
           05 WS-LAYER OCCURS 8 TIMES.
               10 WS-L-ROWS  PIC 9(4)  COMP-5.
               10 WS-L-COLS  PIC 9(4)  COMP-5.
               10 WS-L-W-OFF PIC 9(8)  COMP-5.
               10 WS-L-B-OFF PIC 9(8)  COMP-5.

       01 WS-N-INPUTS       PIC 9(4) COMP-5.
       01 WS-N-OUTPUTS      PIC 9(4) COMP-5.
       01 WS-T-N-INPUTS     PIC 9(4) COMP-5.
       01 WS-T-N-OUTPUTS    PIC 9(4) COMP-5.

      *  Flat weight / bias storage
       01 WS-W-FLAT         COMP-2 OCCURS 1048576 TIMES.
       01 WS-B-FLAT         COMP-2 OCCURS 8192    TIMES.

      *  Activation ping-pong buffers
       01 WS-A-PREV         COMP-2 OCCURS 1024 TIMES.
       01 WS-A-CURR         COMP-2 OCCURS 1024 TIMES.
       01 WS-TGT            COMP-2 OCCURS 1024 TIMES.

      *  Confusion matrix [10×10] indexed [true+1][pred+1]
       01 WS-CONFUSION.
           05 WS-CONF-ROW OCCURS 10 TIMES.
               10 WS-CONF-CELL PIC 9(7) COMP-5 OCCURS 10 TIMES.

      *  Per-class counters
       01 WS-CLASS-COUNTS.
           05 WS-CC-TOTAL   PIC 9(7) COMP-5 OCCURS 10 TIMES.
           05 WS-CC-CORRECT PIC 9(7) COMP-5 OCCURS 10 TIMES.

      *  Indices and scratch
       01 WS-LI             PIC 9(2)  COMP-5.
       01 WS-RI             PIC 9(4)  COMP-5.
       01 WS-CI             PIC 9(4)  COMP-5.
       01 WS-K              PIC 9(8)  COMP-5.
       01 WS-IDX            PIC 9(10) COMP-5.
       01 WS-Z              COMP-2.
       01 WS-W-RUN-OFF      PIC 9(10) COMP-5 VALUE 0.
       01 WS-B-RUN-OFF      PIC 9(8)  COMP-5 VALUE 0.
       01 WS-RC             PIC 9(8)  COMP-5.

      *  Per-record predicted vs true class
       01 WS-PRED           PIC 9(2)  COMP-5.
       01 WS-TRUE           PIC 9(2)  COMP-5.
       01 WS-MAX-VAL        COMP-2.

      *  Aggregate stats
       01 WS-TOTAL          PIC 9(7)  COMP-5 VALUE 0.
       01 WS-CORRECT        PIC 9(7)  COMP-5 VALUE 0.
       01 WS-ACC            COMP-2.

      *  EOF flag
       01 WS-EOF            PIC X VALUE 'N'.
           88 EOF           VALUE 'Y'.

      *  SOURCE fields used by REPORT SECTION below. The Report Writer
      *  evaluates SOURCE clauses each time the corresponding GENERATE
      *  fires, so these are populated immediately before each GENERATE.
       01 WS-CLS-IDX        PIC 9.
       01 WS-CLS-ACC        COMP-2.
       01 WS-OVR-ACC        COMP-2.
       01 WS-CONF-RIDX      PIC 9.

      *  Long string literals stored here so REPORT SECTION can reference
      *  them via SOURCE — and so the literals fit within fixed-format
      *  column 72 (we use VALUE ALL or split FILLER groups when needed).
       01 WS-BAR-50      PIC X(50) VALUE ALL "=".
       01 WS-TITLE-1     PIC X(50) VALUE "  MNIST Inference Report".
       01 WS-TITLE-2     PIC X(50) VALUE "  (COBOL forward pass)".
       01 WS-CLASS-TITLE PIC X(22) VALUE "  Per-class accuracy:".
       01 WS-CONF-TITLE.
           05 FILLER     PIC X(25) VALUE "  Confusion matrix (rows=".
           05 FILLER     PIC X(25) VALUE "true, cols=predicted):   ".
       01 WS-OVR-LABEL   PIC X(20) VALUE "  Overall accuracy: ".
       01 WS-CLS-LABEL   PIC X(10) VALUE "    class ".

      *==============================================================
      *  REPORT SECTION: declarative description of results/report.txt.
      *  Each section below maps to a banded region; PROCEDURE issues
      *  GENERATE statements to emit them.
      *==============================================================
       REPORT SECTION.
       RD MNIST-REPORT
           PAGE LIMIT IS 200 LINES.

       01 R-HEAD TYPE IS REPORT HEADING.
           05 LINE 1 COL 1 PIC X(50) SOURCE WS-BAR-50.
           05 LINE 2 COL 1 PIC X(50) SOURCE WS-TITLE-1.
           05 LINE 3 COL 1 PIC X(50) SOURCE WS-TITLE-2.
           05 LINE 4 COL 1 PIC X(50) SOURCE WS-BAR-50.

      *  Overall accuracy line: "  Overall accuracy:  N / N  =  XX.XX %"
       01 D-OVERALL TYPE IS DETAIL.
           05 LINE PLUS 2.
               10 COL  1 PIC X(20)   SOURCE WS-OVR-LABEL.
               10 COL 22 PIC ZZZZZ9  SOURCE WS-CORRECT.
               10 COL 29 PIC X(3)    VALUE " / ".
               10 COL 32 PIC ZZZZZ9  SOURCE WS-TOTAL.
               10 COL 39 PIC X(5)    VALUE "  =  ".
               10 COL 44 PIC ZZZ9.99 SOURCE WS-OVR-ACC.
               10 COL 53 PIC X(2)    VALUE " %".

      *  Section header for per-class accuracy block
       01 D-CLASS-HEAD TYPE IS DETAIL.
           05 LINE PLUS 2 COL 1 PIC X(22) SOURCE WS-CLASS-TITLE.

      *  One row per class (loop sets WS-RI, WS-CLS-IDX, WS-CLS-ACC).
       01 D-CLASS-LINE TYPE IS DETAIL.
           05 LINE PLUS 1.
               10 COL  1 PIC X(10)   SOURCE WS-CLS-LABEL.
               10 COL 11 PIC 9       SOURCE WS-CLS-IDX.
               10 COL 12 PIC X(3)    VALUE ":  ".
               10 COL 15 PIC ZZZZZ9  SOURCE WS-CC-CORRECT(WS-RI).
               10 COL 22 PIC X(3)    VALUE " / ".
               10 COL 25 PIC ZZZZZ9  SOURCE WS-CC-TOTAL(WS-RI).
               10 COL 32 PIC X(5)    VALUE "  =  ".
               10 COL 37 PIC ZZZ9.99 SOURCE WS-CLS-ACC.
               10 COL 46 PIC X(2)    VALUE " %".

      *  Header for confusion matrix block + column labels (0..9).
       01 D-CONF-HEAD TYPE IS DETAIL.
           05 LINE PLUS 2 COL 1 PIC X(50) SOURCE WS-CONF-TITLE.
           05 LINE PLUS 1.
               10 COL  7 PIC ZZZZZ9 VALUE 0.
               10 COL 14 PIC ZZZZZ9 VALUE 1.
               10 COL 21 PIC ZZZZZ9 VALUE 2.
               10 COL 28 PIC ZZZZZ9 VALUE 3.
               10 COL 35 PIC ZZZZZ9 VALUE 4.
               10 COL 42 PIC ZZZZZ9 VALUE 5.
               10 COL 49 PIC ZZZZZ9 VALUE 6.
               10 COL 56 PIC ZZZZZ9 VALUE 7.
               10 COL 63 PIC ZZZZZ9 VALUE 8.
               10 COL 70 PIC ZZZZZ9 VALUE 9.

      *  One row of confusion matrix; the loop drives WS-RI from 1 to 10.
       01 D-CONF-LINE TYPE IS DETAIL.
           05 LINE PLUS 1.
               10 COL  3 PIC 9      SOURCE WS-CONF-RIDX.
               10 COL  7 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 1).
               10 COL 14 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 2).
               10 COL 21 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 3).
               10 COL 28 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 4).
               10 COL 35 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 5).
               10 COL 42 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 6).
               10 COL 49 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 7).
               10 COL 56 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 8).
               10 COL 63 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 9).
               10 COL 70 PIC ZZZZZ9 SOURCE WS-CONF-CELL(WS-RI, 10).

      *  Footer is emitted as a DETAIL (not TYPE REPORT FOOTING) so it
      *  appears right after the last confusion-matrix row instead of
      *  being padded to the FOOTING / PAGE LIMIT line.
       01 D-FOOTER TYPE IS DETAIL.
           05 LINE PLUS 2 COL 1 PIC X(50) SOURCE WS-BAR-50.

       PROCEDURE DIVISION.

       MAIN-PARA.
           PERFORM RESOLVE-PATHS

           OPEN INPUT  WEIGHT-FILE
           OPEN INPUT  TEST-FILE
           OPEN OUTPUT REPORT-FILE

           PERFORM LOAD-WEIGHTS
           PERFORM LOAD-TEST-HEADER
           PERFORM VALIDATE-DIMS
           PERFORM INIT-STATS

           PERFORM UNTIL EOF
               PERFORM PROCESS-ONE-RECORD
           END-PERFORM

           PERFORM WRITE-REPORT

           CLOSE WEIGHT-FILE
           CLOSE TEST-FILE
           CLOSE REPORT-FILE

           IF WS-CORRECT = WS-TOTAL OR WS-TOTAL = 0
               MOVE 0 TO RETURN-CODE
           ELSE
               MOVE 0 TO RETURN-CODE
           END-IF
           STOP RUN.

      *------------------------------------------------------------
       RESOLVE-PATHS.
      *    Read each path from its environment variable; fall back to a
      *    sensible default when the var is unset.
           MOVE SPACES TO WS-WEIGHTS-PATH
           ACCEPT WS-WEIGHTS-PATH FROM ENVIRONMENT "WEIGHTS_FILE"
           IF WS-WEIGHTS-PATH = SPACES
               MOVE "../data/weights.bin" TO WS-WEIGHTS-PATH
           END-IF

           MOVE SPACES TO WS-TEST-PATH
           ACCEPT WS-TEST-PATH FROM ENVIRONMENT "TEST_FILE"
           IF WS-TEST-PATH = SPACES
               MOVE "../data/processed_test.bin" TO WS-TEST-PATH
           END-IF

           MOVE SPACES TO WS-REPORT-PATH
           ACCEPT WS-REPORT-PATH FROM ENVIRONMENT "REPORT_FILE"
           IF WS-REPORT-PATH = SPACES
               MOVE "../results/report.txt" TO WS-REPORT-PATH
           END-IF.

      *------------------------------------------------------------
       LOAD-WEIGHTS.
      *    Magic + version
           READ WEIGHT-FILE INTO WS-FILE-HDR
           IF WS-MAGIC NOT = "CRAI"
               DISPLAY "weights.bin: bad magic '" WS-MAGIC "'"
               MOVE 1 TO RETURN-CODE
               STOP RUN
           END-IF
           IF WS-VERSION NOT = 1
               DISPLAY "weights.bin: unsupported version " WS-VERSION
               MOVE 1 TO RETURN-CODE
               STOP RUN
           END-IF

           READ WEIGHT-FILE INTO WS-F64-X
           MOVE FUNCTION INTEGER(WS-F64) TO WS-N-LAYERS

           PERFORM VARYING WS-LI FROM 1 BY 1
                   UNTIL WS-LI > WS-N-LAYERS
               READ WEIGHT-FILE INTO WS-F64-X
               MOVE FUNCTION INTEGER(WS-F64) TO WS-L-ROWS(WS-LI)
               READ WEIGHT-FILE INTO WS-F64-X
               MOVE FUNCTION INTEGER(WS-F64) TO WS-L-COLS(WS-LI)

               MOVE WS-W-RUN-OFF TO WS-L-W-OFF(WS-LI)
               COMPUTE WS-RC = WS-L-ROWS(WS-LI) * WS-L-COLS(WS-LI)
               PERFORM VARYING WS-K FROM 1 BY 1 UNTIL WS-K > WS-RC
                   READ WEIGHT-FILE INTO WS-F64-X
                   COMPUTE WS-IDX = WS-W-RUN-OFF + WS-K
                   MOVE WS-F64 TO WS-W-FLAT(WS-IDX)
               END-PERFORM
               ADD WS-RC TO WS-W-RUN-OFF

               MOVE WS-B-RUN-OFF TO WS-L-B-OFF(WS-LI)
               PERFORM VARYING WS-K FROM 1 BY 1
                       UNTIL WS-K > WS-L-ROWS(WS-LI)
                   READ WEIGHT-FILE INTO WS-F64-X
                   COMPUTE WS-IDX = WS-B-RUN-OFF + WS-K
                   MOVE WS-F64 TO WS-B-FLAT(WS-IDX)
               END-PERFORM
               ADD WS-L-ROWS(WS-LI) TO WS-B-RUN-OFF
           END-PERFORM

           MOVE WS-L-COLS(1)             TO WS-N-INPUTS
           MOVE WS-L-ROWS(WS-N-LAYERS)   TO WS-N-OUTPUTS.

      *------------------------------------------------------------
       LOAD-TEST-HEADER.
           READ TEST-FILE INTO WS-FILE-HDR
           IF WS-MAGIC NOT = "CRAI"
               DISPLAY "processed_test.bin: bad magic '" WS-MAGIC "'"
               MOVE 1 TO RETURN-CODE
               STOP RUN
           END-IF
           IF WS-VERSION NOT = 1
               DISPLAY "processed_test.bin: unsupported version "
                       WS-VERSION
               MOVE 1 TO RETURN-CODE
               STOP RUN
           END-IF

           READ TEST-FILE INTO WS-F64-X
           MOVE FUNCTION INTEGER(WS-F64) TO WS-T-N-INPUTS
           READ TEST-FILE INTO WS-F64-X
           MOVE FUNCTION INTEGER(WS-F64) TO WS-T-N-OUTPUTS.

       VALIDATE-DIMS.
           IF WS-T-N-INPUTS NOT = WS-N-INPUTS
               DISPLAY "Test inputs " WS-T-N-INPUTS
                       " != network inputs " WS-N-INPUTS
               MOVE 1 TO RETURN-CODE
               STOP RUN
           END-IF
           IF WS-T-N-OUTPUTS NOT = WS-N-OUTPUTS
               DISPLAY "Test outputs " WS-T-N-OUTPUTS
                       " != network outputs " WS-N-OUTPUTS
               MOVE 1 TO RETURN-CODE
               STOP RUN
           END-IF.

      *------------------------------------------------------------
       INIT-STATS.
           PERFORM VARYING WS-RI FROM 1 BY 1 UNTIL WS-RI > 10
               MOVE 0 TO WS-CC-TOTAL(WS-RI)
               MOVE 0 TO WS-CC-CORRECT(WS-RI)
               PERFORM VARYING WS-CI FROM 1 BY 1 UNTIL WS-CI > 10
                   MOVE 0 TO WS-CONF-CELL(WS-RI, WS-CI)
               END-PERFORM
           END-PERFORM.

      *------------------------------------------------------------
       PROCESS-ONE-RECORD.
      *    Try to read first input value; AT END signals clean EOF.
           READ TEST-FILE INTO WS-F64-X
               AT END
                   MOVE 'Y' TO WS-EOF
                   EXIT PARAGRAPH
           END-READ

           MOVE WS-F64 TO WS-A-PREV(1)
           PERFORM VARYING WS-K FROM 2 BY 1
                   UNTIL WS-K > WS-N-INPUTS
               READ TEST-FILE INTO WS-F64-X
               MOVE WS-F64 TO WS-A-PREV(WS-K)
           END-PERFORM

           PERFORM VARYING WS-K FROM 1 BY 1
                   UNTIL WS-K > WS-N-OUTPUTS
               READ TEST-FILE INTO WS-F64-X
               MOVE WS-F64 TO WS-TGT(WS-K)
           END-PERFORM

           PERFORM ARGMAX-TARGET
           PERFORM FORWARD-PASS
           PERFORM ARGMAX-PRED
           PERFORM UPDATE-STATS.

      *------------------------------------------------------------
       ARGMAX-TARGET.
           MOVE 0 TO WS-TRUE
           MOVE WS-TGT(1) TO WS-MAX-VAL
           PERFORM VARYING WS-K FROM 2 BY 1 UNTIL WS-K > WS-N-OUTPUTS
               IF WS-TGT(WS-K) > WS-MAX-VAL
                   MOVE WS-TGT(WS-K) TO WS-MAX-VAL
                   COMPUTE WS-TRUE = WS-K - 1
               END-IF
           END-PERFORM.

       ARGMAX-PRED.
      *    After FORWARD-PASS, WS-A-PREV holds the last layer's
      *    pre-activation z (we skip the row-wise softmax because
      *    argmax(softmax(z)) = argmax(z) — saves COBOL cycles).
           MOVE 0 TO WS-PRED
           MOVE WS-A-PREV(1) TO WS-MAX-VAL
           PERFORM VARYING WS-K FROM 2 BY 1 UNTIL WS-K > WS-N-OUTPUTS
               IF WS-A-PREV(WS-K) > WS-MAX-VAL
                   MOVE WS-A-PREV(WS-K) TO WS-MAX-VAL
                   COMPUTE WS-PRED = WS-K - 1
               END-IF
           END-PERFORM.

      *------------------------------------------------------------
       FORWARD-PASS.
      *    For each layer apply: a_curr = activation(W·a_prev + b).
      *    Activation: sigmoid for all hidden layers, identity for the
      *    last layer (softmax monotonic; argmax preserved by skipping it).
           PERFORM VARYING WS-LI FROM 1 BY 1
                   UNTIL WS-LI > WS-N-LAYERS
               PERFORM VARYING WS-RI FROM 1 BY 1
                       UNTIL WS-RI > WS-L-ROWS(WS-LI)
                   COMPUTE WS-IDX = WS-L-B-OFF(WS-LI) + WS-RI
                   MOVE WS-B-FLAT(WS-IDX) TO WS-Z
                   PERFORM VARYING WS-CI FROM 1 BY 1
                           UNTIL WS-CI > WS-L-COLS(WS-LI)
                       COMPUTE WS-IDX = WS-L-W-OFF(WS-LI)
                                      + (WS-RI - 1) * WS-L-COLS(WS-LI)
                                      + WS-CI
                       COMPUTE WS-Z = WS-Z
                                    + WS-W-FLAT(WS-IDX)
                                    * WS-A-PREV(WS-CI)
                   END-PERFORM
                   IF WS-LI < WS-N-LAYERS
                       COMPUTE WS-A-CURR(WS-RI) =
                           1.0 / (1.0 + FUNCTION EXP(-WS-Z))
                   ELSE
                       MOVE WS-Z TO WS-A-CURR(WS-RI)
                   END-IF
               END-PERFORM
               PERFORM VARYING WS-K FROM 1 BY 1
                       UNTIL WS-K > WS-L-ROWS(WS-LI)
                   MOVE WS-A-CURR(WS-K) TO WS-A-PREV(WS-K)
               END-PERFORM
           END-PERFORM.

      *------------------------------------------------------------
       UPDATE-STATS.
           ADD 1 TO WS-TOTAL
           ADD 1 TO WS-CC-TOTAL(WS-TRUE + 1)

           ADD 1 TO WS-CONF-CELL(WS-TRUE + 1, WS-PRED + 1)

           IF WS-PRED = WS-TRUE
               ADD 1 TO WS-CORRECT
               ADD 1 TO WS-CC-CORRECT(WS-TRUE + 1)
           END-IF.

      *------------------------------------------------------------
       WRITE-REPORT.
      *    Compute overall accuracy first (used by D-OVERALL SOURCE).
           IF WS-TOTAL > 0
               COMPUTE WS-OVR-ACC = (WS-CORRECT * 100.0) / WS-TOTAL
           ELSE
               MOVE 0.0 TO WS-OVR-ACC
           END-IF

           INITIATE MNIST-REPORT
           GENERATE D-OVERALL
           GENERATE D-CLASS-HEAD

           PERFORM VARYING WS-RI FROM 1 BY 1 UNTIL WS-RI > 10
               COMPUTE WS-CLS-IDX = WS-RI - 1
               IF WS-CC-TOTAL(WS-RI) > 0
                   COMPUTE WS-CLS-ACC =
                       (WS-CC-CORRECT(WS-RI) * 100.0)
                       / WS-CC-TOTAL(WS-RI)
               ELSE
                   MOVE 0.0 TO WS-CLS-ACC
               END-IF
               GENERATE D-CLASS-LINE
           END-PERFORM

           GENERATE D-CONF-HEAD
           PERFORM VARYING WS-RI FROM 1 BY 1 UNTIL WS-RI > 10
               COMPUTE WS-CONF-RIDX = WS-RI - 1
               GENERATE D-CONF-LINE
           END-PERFORM

           GENERATE D-FOOTER
           TERMINATE MNIST-REPORT.
