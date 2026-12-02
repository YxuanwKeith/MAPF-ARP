#pragma once
#include "BasicLNS.h"
#include "WeightAStar.h"
#include "WeightTable.h"
#include <unordered_map>
#include <limits>

// LNSW: Weighted neighborhood search operator built on penalty table
class LNSW final : public BasicLNS
{
public:
    struct LNSConfig
    {
        std::string init_algo = "PP";
        std::string replan_algo = "PP";
        std::string destroy_strategy = "RandomWalkProb";
        std::string init_destroy_strategy = "Adaptive";
        bool init_lns = true;
        bool use_sipp = true;
        int neighbor_size = 25;
        int max_iterations = -1;
        int uniform_neighbor = 0;
        double tabu_discount = 1.0;
        double replan_time_limit = -1;
    };

    LNSW(const Instance& instance, double time_limit, int neighbor_size, int screen,
         double base_penalty, double penalty_delta, int max_iterations,
         double goal_penalty_threshold = 10.0, int beam_width = 0,
         int penalty_perturbation = 0, bool enable_post_lns = true,
         bool enable_fallback = true, double fallback_time_ratio = 0.9);
    ~LNSW();

    bool run();
    void writePathsToFile(const string& file_name) const;
    void writeIterStatsToFile(const string& file_name) const;
    void writeResultToFile(const string& file_name) const;
    void validateSolution() const;
    void getCurrentPaths(vector<Path>& out_paths) const;
    void applyPostLNSResult(const vector<Path>* new_paths, int new_sum_of_costs,
                            double extra_runtime, const list<IterationStats>& post_iterations);
    string getSolverName() const override { return "LNSW"; }
    int getInitialSumOfCosts() const { return initial_sum_of_costs; }
    double getInitialSolutionRuntime() const { return initial_solution_runtime; }
    int getRemainingConflicts() const { return (int)getConflictCount(); }
    int getFinalDelay() const { return path_cost_sum - sum_of_distances; }
    void setLNSConfig(const LNSConfig& cfg) { lns_cfg = cfg; }

private:
    
    struct WeightedAgent
    {
        int id = -1;
        WeightAStar* solver = nullptr;
        Path path;
        double weighted_cost = 0;
        int path_cost = 0;
        ~WeightedAgent() { delete solver; }
    };

    vector<WeightedAgent> agents;
    WeightTable table;
    std::vector<int> goal_owner_map;
    std::vector<int> last_arrival_time;
    std::vector<std::vector<int>> cached_shortest_distances;
    struct StageResult
    {
        string label;
        bool triggered = false;
        bool applied = false;
        double runtime_used = 0;
        int cost_before = 0;
        int cost_after = 0;
        int delay_before = 0;
        int delay_after = 0;
        size_t conflicts_before = 0;
        size_t conflicts_after = 0;
        string note;
    };
    struct DynamicHeuristicCacheEntry
    {
        vector<double> values;
        GoalKey cached_goal;
        bool valid = false;
    };
    std::vector<DynamicHeuristicCacheEntry> dynamic_heuristic_cache;

    double base_penalty;
    double penalty_delta;
    int max_iterations;
    double goal_penalty_threshold;
    int beam_width;
    int current_iteration = 0;
    int penalty_perturbation_interval = 0;
    int stagnant_iterations = 0;
    size_t best_conflict_count = std::numeric_limits<size_t>::max();
    int initial_sum_of_costs = -1;
    double initial_solution_runtime = 0;
    int sum_of_distances = 0;
    double total_weighted_cost = 0;
    int path_cost_sum = 0;
    bool post_lns_enabled = true;
    bool fallback_enabled = true;
    double fallback_ratio = 0.9;
    LNSConfig lns_cfg;

    bool initializeSolutions();
    bool replanAgents(const vector<int>& agent_ids, const WeightConflict* conflict = nullptr);
    WeightConflict selectConflict();
    vector<int> getConflictAgents(const WeightConflict& conflict) const;
    void removeAgents(const vector<int>& agent_ids);
    bool insertAgentPath(int agent_id, const Path& path);
    int computeSolutionCost() const;
    void addPenalty(const WeightConflict& conflict, const vector<int>& conflicted_agents);
    size_t getConflictCount() const;
    int getPathCost(const Path& path) const;
    void updateRecordedCost();
    double computePenaltyCost() const;
    void logConflictSnapshot(size_t limit) const;
    void logConflictDetail(const WeightConflict& conflict) const;
    vector<int> getVectorAgent(const std::unordered_set<int>& agents) const;
    vector<int> getUniqueAgent(const AgentTimeNodes& agent_times) const;
    WeightAStar::PlanMode determinePlanMode(int agent_id, const WeightConflict* conflict,
                                            GoalKey& goal_key, bool& has_goal) const;
    const vector<double>* getDynamicHeuristic(int agent_id, const GoalKey& goal_key);
    void computeDynamicHeuristicValues(int agent_id, vector<double>& buffer) const;
    void checkHardGoal(const GoalKey& goal_key, const vector<int>& conflicted_agents);
    void applyPenaltyPerturbation();

    bool penaltyCheck() const;
    void verifyIncrementalState(const string& context) const;
    void collectConflictingAgents(std::vector<char>& conflict_mask) const;
    StageResult runPostLNSOptimization(double remaining_time, bool allow_conflicts,
                                       const std::vector<char>* frozen_mask,
                                       const std::string& label);
    void logStageSummary(const StageResult& stage);
    StageResult makeSkippedStage(const string& label, const string& reason) const;
    bool validatePathsForLogging() const;
};
