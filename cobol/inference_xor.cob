       IDENTIFICATION DIVISION.
       PROGRAM-ID. INFERENCE-XOR.

      *  Regression-style inference for the XOR demo: reads weights.bin,
      *  runs forward pass on the 4 hardcoded XOR cases, and writes a
      *  PASS/FAIL report.
      *
      *  This is the legacy single-output inference kept for the XOR
      *  end-to-end test (`scripts/run_xor.sh`). For multi-class
      *  classification (MNIST) use `inference.cob`.

       ENVIRONMENT DIVISION.
       INPUT-OUTPUT SECTION.
       FILE-CONTROL.
           SELECT WEIGHT-FILE ASSIGN TO "../data/weights.bin"
               ORGANIZATION IS SEQUENTIAL
               ACCESS MODE  IS SEQUENTIAL.
           SELECT REPORT-FILE ASSIGN TO "../results/report.txt"
               ORGANIZATION IS LINE SEQUENTIAL.

       DATA DIVISION.
       FILE SECTION.

       FD WEIGHT-FILE.
       01 WEIGHT-REC        PIC X(8).

       FD REPORT-FILE.
       01 REPORT-LINE       PIC X(80).

       WORKING-STORAGE SECTION.

       01 WS-F64            COMP-2.
       01 WS-F64-X          REDEFINES WS-F64 PIC X(8).

       01 WS-FILE-HDR.
           05 WS-MAGIC      PIC X(4).
           05 WS-VERSION    PIC 9(9) COMP-5.

       01 WS-N-LAYERS       PIC 9(2)  COMP-5 VALUE 0.
       01 WS-LAYERS.
           05 WS-LAYER OCCURS 8 TIMES.
               10 WS-L-ROWS  PIC 9(4)  COMP-5.
               10 WS-L-COLS  PIC 9(4)  COMP-5.
               10 WS-L-W-OFF PIC 9(8)  COMP-5.
               10 WS-L-B-OFF PIC 9(8)  COMP-5.

       01 WS-W-FLAT         COMP-2 OCCURS 1048576 TIMES.
       01 WS-B-FLAT         COMP-2 OCCURS 8192    TIMES.

       01 WS-A-PREV         COMP-2 OCCURS 1024 TIMES.
       01 WS-A-CURR         COMP-2 OCCURS 1024 TIMES.

       01 WS-LI             PIC 9(2)  COMP-5.
       01 WS-RI             PIC 9(4)  COMP-5.
       01 WS-CI             PIC 9(4)  COMP-5.
       01 WS-K              PIC 9(8)  COMP-5.
       01 WS-IDX            PIC 9(10) COMP-5.
       01 WS-Z              COMP-2.
       01 WS-W-RUN-OFF      PIC 9(10) COMP-5 VALUE 0.
       01 WS-B-RUN-OFF      PIC 9(8)  COMP-5 VALUE 0.
       01 WS-RC             PIC 9(8)  COMP-5.

       01 WS-CASES.
           05 WS-CASE OCCURS 4 TIMES.
               10 WS-X1     COMP-2.
               10 WS-X2     COMP-2.
               10 WS-TGT    COMP-2.

       01 WS-I              PIC 9(2)  COMP-5.
       01 WS-OUT            COMP-2.
       01 WS-ALL-PASS       PIC X VALUE 'Y'.
       01 WS-PASS-FLAG      PIC X(4).

       01 WS-DX1            PIC 9.
       01 WS-DX2            PIC 9.
       01 WS-DPRED          PIC 9.9(4).
       01 WS-LINE           PIC X(80).

       PROCEDURE DIVISION.

       MAIN-PARA.
           OPEN INPUT  WEIGHT-FILE
           OPEN OUTPUT REPORT-FILE
           PERFORM LOAD-WEIGHTS
           PERFORM SETUP-CASES
           PERFORM WRITE-HEADER
           PERFORM VARYING WS-I FROM 1 BY 1 UNTIL WS-I > 4
               PERFORM FORWARD-PASS
               PERFORM WRITE-RESULT
           END-PERFORM
           PERFORM WRITE-FOOTER
           CLOSE WEIGHT-FILE
           CLOSE REPORT-FILE
           IF WS-ALL-PASS = 'Y'
               MOVE 0 TO RETURN-CODE
           ELSE
               MOVE 1 TO RETURN-CODE
           END-IF
           STOP RUN.

      *------------------------------------------------------------
       LOAD-WEIGHTS.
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
           END-PERFORM.

      *------------------------------------------------------------
       SETUP-CASES.
           MOVE 0.0 TO WS-X1(1)  WS-X2(1)  WS-TGT(1)
           MOVE 0.0 TO WS-X1(2)
           MOVE 1.0 TO WS-X2(2)  WS-TGT(2)
           MOVE 1.0 TO WS-X1(3)
           MOVE 0.0 TO WS-X2(3)
           MOVE 1.0 TO WS-TGT(3)
           MOVE 1.0 TO WS-X1(4)  WS-X2(4)
           MOVE 0.0 TO WS-TGT(4).

      *------------------------------------------------------------
       FORWARD-PASS.
           MOVE WS-X1(WS-I) TO WS-A-PREV(1)
           MOVE WS-X2(WS-I) TO WS-A-PREV(2)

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
                   COMPUTE WS-A-CURR(WS-RI) =
                       1.0 / (1.0 + FUNCTION EXP(-WS-Z))
               END-PERFORM
               PERFORM VARYING WS-K FROM 1 BY 1
                       UNTIL WS-K > WS-L-ROWS(WS-LI)
                   MOVE WS-A-CURR(WS-K) TO WS-A-PREV(WS-K)
               END-PERFORM
           END-PERFORM

           MOVE WS-A-PREV(1) TO WS-OUT.

      *------------------------------------------------------------
       WRITE-RESULT.
           EVALUATE TRUE
               WHEN WS-TGT(WS-I) < 0.5 AND WS-OUT < 0.1
                   MOVE "PASS" TO WS-PASS-FLAG
               WHEN WS-TGT(WS-I) >= 0.5 AND WS-OUT > 0.9
                   MOVE "PASS" TO WS-PASS-FLAG
               WHEN OTHER
                   MOVE "FAIL" TO WS-PASS-FLAG
                   MOVE 'N' TO WS-ALL-PASS
           END-EVALUATE

           MOVE FUNCTION INTEGER(WS-X1(WS-I)) TO WS-DX1
           MOVE FUNCTION INTEGER(WS-X2(WS-I)) TO WS-DX2
           MOVE WS-OUT TO WS-DPRED

           MOVE SPACES TO WS-LINE
           STRING "  [" DELIMITED SIZE
                  WS-DX1 DELIMITED SIZE
                  ", " DELIMITED SIZE
                  WS-DX2 DELIMITED SIZE
                  "] -> " DELIMITED SIZE
                  WS-DPRED DELIMITED SIZE
                  "  " DELIMITED SIZE
                  WS-PASS-FLAG DELIMITED SIZE
               INTO WS-LINE
           MOVE WS-LINE TO REPORT-LINE
           WRITE REPORT-LINE.

      *------------------------------------------------------------
       WRITE-HEADER.
           MOVE "============================================"
               TO REPORT-LINE
           WRITE REPORT-LINE
           MOVE "  XOR Inference — COBOL forward pass       "
               TO REPORT-LINE
           WRITE REPORT-LINE
           MOVE "  Weights trained by Rust, inferred by COBOL"
               TO REPORT-LINE
           WRITE REPORT-LINE
           MOVE "============================================"
               TO REPORT-LINE
           WRITE REPORT-LINE
           MOVE SPACES TO REPORT-LINE
           WRITE REPORT-LINE.

       WRITE-FOOTER.
           MOVE SPACES TO REPORT-LINE
           WRITE REPORT-LINE
           MOVE "============================================"
               TO REPORT-LINE
           WRITE REPORT-LINE
           IF WS-ALL-PASS = 'Y'
               MOVE "  RESULT: ALL TESTS PASSED" TO REPORT-LINE
           ELSE
               MOVE "  RESULT: SOME TESTS FAILED" TO REPORT-LINE
           END-IF
           WRITE REPORT-LINE
           MOVE "============================================"
               TO REPORT-LINE
           WRITE REPORT-LINE.
