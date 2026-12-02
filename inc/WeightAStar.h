#pragma once
#include "SingleAgentSolver.h"
#include "WeightTable.h"
#include <cmath>
#include <limits>
#include <unordered_map>

// LNSW: weighted single-agent search that accumulates penalties instead of hard conflicts
class WeightAStar final : public SingleAgentSolver
{
public:
    enum class PlanMode { DefaultAStar, HardGoalOwner, HardGoalBlocker };

    WeightAStar(const Instance& instance, int agent, WeightTable& table, int max_timestep = 256,
                int screen = 0, int beam_width = 0);

    Path findWeightedPath(PlanMode mode = PlanMode::DefaultAStar,
                          const vector<double>* heuristic = nullptr);
    double getLastPlanCost() const { return last_plan_cost; }

    Path findOptimalPath(const HLNode& node, const ConstraintTable& initial_constraints,
                         const vector<Path*>& paths, int agent, int lower_bound) override;
    pair<Path, int> findSuboptimalPath(const HLNode& node, const ConstraintTable& initial_constraints,
                                       const vector<Path*>& paths, int agent, int lowerbound,
                                       double w) override;
    Path findPath(const ConstraintTable& constraint_table) override;
    int getTravelTime(int start, int end, const ConstraintTable& constraint_table,
                      int upper_bound) override;
    string getName() const override { return "WeightAStar"; }
private:
    struct Node
    {
        int location = -1;
        int timestep = 0;
        double g = 0;
        double h = 0;
        Node* parent = nullptr;
    };

    struct CompareNode
    {
        bool operator()(const Node* lhs, const Node* rhs) const
        {
            auto f1 = lhs->g + lhs->h;
            auto f2 = rhs->g + rhs->h;
            if (fabs(f1 - f2) < 1e-6)
                return lhs->g < rhs->g;
            return f1 > f2;
        }
    };

    WeightTable& table;
    int max_timestep;
    int agent_id;
    int screen = 0;
    int default_beam_width = 0;
    int active_beam_width = 0;
    int map_size = 0;
    bool use_override = false;
    const vector<double>* heuristic_override = nullptr;
    double last_plan_cost = std::numeric_limits<double>::infinity();

    void setHeuristicOverride(const vector<double>* heuristics);
    void clearHeuristicOverride();
    double computeStepCost(int from, int to, int timestep) const;
    Path buildPath(Node* goal) const;
    Path runAStar();
    Path runBeamSearch();
    double getHeuristic(int location) const;
    void configureForMode(PlanMode mode, const vector<double>* heuristic);
    void cleanupAfterSearch();
};
