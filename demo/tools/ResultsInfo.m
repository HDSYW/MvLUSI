function ResultsInfo(result,Para)

if Para. AutoRec == "ON"
    FilePth = sprintf('./AutoResult/Results_%s_%s.txt',result.Mod,Para.time);
    fid = fopen(FilePth, 'a+');
    if result.chongfu==1
        fprintf(fid,'%s\n',Para.name);
    end
    if isfield(result,'p1');   result.p1 = result.p1;  else; result.p1 = 99; end
    if isfield(result,'p2');   result.p2 = result.p2;  else; result.p2 = 99; end
    if isfield(result,'p3');   result.p3 = result.p3;  else; result.p3 = 99; end
    if isfield(result,'p4');   result.p4 = result.p4;  else; result.p4 = 99; end
%     if sum(result.Mod=='L0L1SVM_L')
%     fprintf(fid,'|%.0f|%.2f|%.4f|%.4f|%.4f|%.4f|%.4f|%.4f|%s|\n',result.seed,result.ac_test,result.F, result.GM,result.p1, result.p2,result.p3,result.p4, result.nsv);
%     else
%     fprintf(fid,'|%.0f|%.2f|%.4f|%.4f|%.4f|%.4f|%.4f|%.4f|%.0f|\n',result.seed,result.ac_test,result.F, result.GM,result.p1, result.p2,result.p3,result.p4, result.nsv);
%     end
    fprintf(fid,'|%.0f|%.2f|%.4f|%.4f|%.4f|%.4f|%.4f|%.4f|\n',result.seed,result.ac_test,result.F, result.GM,result.p1, result.p2,result.p3,result.p4);
    status=fclose(fid);
end
end